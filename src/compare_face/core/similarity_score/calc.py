r"""類似スコア算出の実行（GUI 非依存）。

比較対象フォルダの採用画像（類似確率と同じ採用基準: 骨格ルール・肩の逆転 < 0.10・両目間隔比・切り出し短辺）の特徴量を
CVLFace × RetinaFace-R50（類似確率と同じ）で出し、検索元 × 顔の高さの閾値（既定は類似確率と同じ 40px 以上の 1 通り）ごとに
検索先の追跡IDのスコアと、画像ペア単位で出すための画像ペアの類似度を出して算出結果ファイルに保存する。
顔の高さの閾値は検索元・同一人物・他人の画像のすべてに当てる。
類似確率のレポート（similarity_prob.spec.TrackIndex）と同じく、顔画像の直上のフォルダの名前に全角文字を含む画像は比較対象外
（in_fullwidth_dir）。追跡IDの登場時刻（TrackInfo.first_time）も類似確率と同じく、その追跡IDの画像（採用基準・顔の高さに外れる画像も
含む。old・全角フォルダは除く）の最早の時刻。
"""
from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from ..common.settings import PROJECT_ROOT
from ..report.cache import EmbeddingCache
from ..report.gallery import GalleryEntry, entry_seconds, in_excluded_dir, load_entry, scan_gallery
from ..report.gate import apply_gate_filter
from ..report.pipeline import _stats_note, embed_entries
from ..report.query_set import match_originals
from ..similarity_prob.compute import FEATURE_MODEL, LANDMARK_MODEL, load_models
from ..similarity_prob.spec import ADOPT_GATE, TrackKey, entry_key, format_groups, in_fullwidth_dir
from .result import ScoreResult, SourceInfo, TrackInfo, default_result_path, save_result
from .scores import DEFAULT_MERGE_SEC, DEFAULT_TOPK_PCTS, THRESHOLDS, Block, check_topk_pcts, compute_block

def adopt_text(thresholds=THRESHOLDS) -> str:
    th = " / ".join(f"{t:g}" for t in thresholds)
    height = f"{th}px 以上の画像だけを使い（類似確率と同じ）" if len(thresholds) == 1 else f"列の閾値（{th}px 以上の画像）で"
    return (f"{ADOPT_GATE.describe()}（類似確率と同じ）。顔の高さは {height}、"
            "検索元・同一人物・他人の画像のすべてに同じ条件を当てる。顔の高さが記録されていない画像は通ったとみなす。"
            "old フォルダと、顔画像の直上のフォルダ名に全角文字を含む画像は使わない（類似確率と同じ）")


ADOPT_TEXT = adopt_text()


def _height(e: GalleryEntry) -> float:
    return float("inf") if e.face_height is None else float(e.face_height)


def _image_source(path: Path, gallery_dir: Path, scanned: list[GalleryEntry], key_index: dict) -> tuple[GalleryEntry, int | None]:
    """検索元の顔画像を、比較対象の画像と同じ条件で扱う。戻り値: (使うエントリ, その画像の追跡IDの番号 or None)。
    比較対象に同じ画像（サイズ + MD5 が一致。検索元セットへのコピーも元の画像に結び付く）があれば、その画像の顔の高さ・採用判定・
    追跡IDを使い、追跡IDは検索先から外す（追跡IDを検索元にするときと同じ）。無ければ画像の json で採用基準を当てる。
    採用基準に外れる・無効・old フォルダの画像と、元の画像が全角文字のフォルダにある画像は検索元にしない
    （比較対象から外れる画像を検索元にだけ使わない）。全角フォルダの判定は元の画像の場所で行う（検索元セットへのコピーの置き場所ではない）。
    scanned = 比較対象フォルダの走査結果（全角フォルダの画像も含む。それ以外は採用基準を当て済み）。"""
    if not path.is_file():
        raise ValueError(f"検索元の顔画像が見つかりません: {path}")
    orig = match_originals([path], scanned).get(path)
    if orig is not None:
        if in_fullwidth_dir(orig.face_path, gallery_dir):
            raise ValueError(f"検索元の顔画像の元の画像のフォルダ名（{orig.face_path.parent.name}）に全角文字があります。比較対象フォルダの中で"
                             "全角文字を含むフォルダの画像は比較対象外（類似確率と同じ）なので、検索元にもしません")
        if not orig.used:
            raise ValueError(f"検索元の顔画像は比較対象で使わない画像です（{orig.invalid_reason or orig.gate_excluded_reason}）。"
                             "採用基準を通る画像を選んでください")
        return orig, key_index.get(entry_key(orig))
    p, root = path.resolve(), gallery_dir.resolve()
    if in_excluded_dir(p, root):
        raise ValueError("検索元の顔画像が old フォルダ（人が外した画像の置き場）の中にあります。比較対象で使わない画像は検索元にしません")
    e0 = load_entry(path)
    reason = "無効画像" if e0.invalid else ADOPT_GATE.reason(e0)
    if reason:
        raise ValueError(f"検索元の顔画像が採用基準に外れています（{e0.invalid_reason or reason}）。採用基準を通る画像を選んでください")
    return e0, None


def _safe_name(s: str) -> str:
    return "".join("_" if c in '\\/:*?"<>|' else c for c in str(s))


def dump_source_faces_dir(pool: list[GalleryEntry], sources: list[SourceInfo], tracks: list[TrackInfo],
                          gal_track: np.ndarray, base: Path | None = None) -> Path:
    """検索元（追跡ID）の特徴量抽出に使った顔画像（pool = 採用基準・顔の高さを通った画像）を
    debug\\debug_pic\\(タイムスタンプ)\\(カメラID)_(映像ファイル)_(追跡ID) にコピーする。戻り値: タイムスタンプのフォルダ。
    検索元が顔画像 1 枚のとき（追跡IDではない）は、その画像を同じ命名のフォルダにコピーする。"""
    root = (base or PROJECT_ROOT / "debug" / "debug_pic") / datetime.now().strftime("%Y%m%d_%H%M%S")
    for s in sources:
        if s.kind == "track" and s.track is not None:
            t = tracks[s.track]
            files = [e.face_path for e, ti in zip(pool, gal_track) if ti == s.track]
        elif s.kind == "image" and s.image_path:
            t = tracks[s.track] if s.track is not None else None
            files = [Path(s.image_path)]
        else:
            continue
        name = _safe_name(f"{t.camera_id}_{t.video_name}_{t.track_id}") if t else _safe_name(Path(s.image_path).stem)
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, out / f.name)
    root.mkdir(parents=True, exist_ok=True)
    return root


def run_score_calc(gallery_dir: Path | str, source: TrackKey | Path | str, groups: list[list[TrackKey]] | None = None,
                   same_line_keys: list[TrackKey] | None = None, all_sources: bool = False,
                   topk_pcts=DEFAULT_TOPK_PCTS, merge_sec: float = DEFAULT_MERGE_SEC,
                   progress=lambda s: None, models=None, out_path: Path | str | None = None,
                   thresholds: tuple = THRESHOLDS, dump_source_faces: bool = False) -> tuple[ScoreResult, Path]:
    """source = 検索元の追跡ID（TrackKey）、その一覧（list[TrackKey]。選んだ順に 1 つずつ検索元にする）、または顔画像のパス。
    検索元ごとの値は、その追跡ID 1 つだけを検索元にしたとき（類似確率と同じ使い方）と同じ（検索元どうしは混ざらない）。
    groups = 同一人物の追跡ID情報（1 行 1 名）。検索元が追跡IDのときは、検索元を含む行の追跡IDを同一人物（赤）にする。
    same_line_keys = 検索元が画像のときの、同一人物となるはずの追跡ID。
    all_sources = True（検索元が追跡ID 1 つのときだけ）なら、検索元を含む行の追跡IDをすべて検索元にする（以前の使い方）。
    topk_pcts = 上位k%平均の k（3 つ。互いに違う値）。
    戻り値: (算出結果, 保存したファイル)"""
    gallery_dir = Path(gallery_dir)
    if not gallery_dir.is_dir():
        raise ValueError(f"比較対象フォルダが見つかりません: {gallery_dir}")
    if merge_sec <= 0:
        raise ValueError("代表ベクトルのマージ単位（秒）は 0 より大きい値を指定してください")
    topk_pcts = check_topk_pcts(topk_pcts)
    groups = [list(g) for g in (groups or [])]
    thresholds = tuple(float(t) for t in thresholds)

    progress("比較対象フォルダを走査中…")
    # 類似確率（TrackIndex）と同じく、顔画像の直上のフォルダ名に全角文字を含む画像は比較対象外
    scanned = scan_gallery(gallery_dir)
    allow = [e for e in scanned if not in_fullwidth_dir(e.face_path, gallery_dir)]
    apply_gate_filter(allow, ADOPT_GATE)
    used = [e for e in allow if e.used]
    if not used:
        raise ValueError("比較対象フォルダに採用できる顔画像がありません")
    keys = sorted({entry_key(e) for e in used})
    key_index = {k: i for i, k in enumerate(keys)}
    first: dict[int, float] = {}
    for e in allow:             # 登場時刻 = その追跡IDの画像の最早（採用外の画像も含む。類似確率の TrackIndex.first_time と同じ）
        i = key_index.get(entry_key(e))
        if i is not None:
            t = entry_seconds(e)
            first[i] = min(first.get(i, t), t)
    tracks = [TrackInfo(k.camera_id, k.video_name, k.track_id, first[i]) for i, k in enumerate(keys)]
    # 比べられる追跡ID = 顔の高さが閾値（一番低いもの）以上の採用画像がある追跡ID（類似確率の TrackIndex と同じく、無ければ使わない）
    usable = {entry_key(e) for e in used if _height(e) >= min(thresholds)}
    need = f"顔の高さ {min(thresholds):g}px 以上の採用画像"          # メッセージ用
    # 検索元の追跡IDが 1 つも使えないなら、時間のかかる特徴量の計算の前に止める
    picks0 = [source] if isinstance(source, TrackKey) else list(source) if isinstance(source, (list, tuple)) else []
    if picks0 and all(isinstance(k, TrackKey) for k in picks0) and all(k not in usable for k in picks0):
        raise ValueError((f"検索元の追跡IDに{need}がありません: " if len(picks0) == 1 else
                          f"選んだ検索元の追跡IDのどれにも、{need}がありません: ") + "、".join(k.label() for k in picks0))

    # 特徴量を出す画像 = 一番低い閾値以上の採用画像（追跡IDの番号順・時刻順に並べる）。この並びが画像表（画像ペアの画像の番号）
    pool = sorted((e for e in used if _height(e) >= min(thresholds)), key=lambda e: (key_index[entry_key(e)], entry_seconds(e), e.ts))
    if not pool:
        raise ValueError(f"顔の高さが {min(thresholds):g}px 以上の採用画像がありません")
    extractor, aligner = models or load_models(progress, FEATURE_MODEL, LANDMARK_MODEL)
    cache = EmbeddingCache(gallery_dir, FEATURE_MODEL, LANDMARK_MODEL)
    cache.load()
    emb, stats = embed_entries(extractor, aligner, pool, lambda i, n: progress(f"顔特徴量を計算中… ({i}/{n})"), cache)
    cache.save()
    progress(f"顔特徴量: {len(pool)} 枚 / {_stats_note(stats, extractor.needs_landmarks)} / キャッシュ再利用 {cache.hits} 件・新規 {cache.misses} 件")
    gal_track = np.array([key_index[entry_key(e)] for e in pool], np.int32)
    gal_times = np.array([entry_seconds(e) for e in pool], np.float64)
    gal_h = np.array([_height(e) for e in pool], np.float64)
    pool_index = {id(e): i for i, e in enumerate(pool)}

    missing: list[str] = []

    def idx_of(k: TrackKey) -> int | None:
        """追跡IDの番号（比べられる画像が無い追跡IDは None にして missing に入れる。検索元・同一人物とも同じ条件）。"""
        i = key_index.get(k) if k in usable else None
        if i is None and k.label() not in missing:
            missing.append(k.label())
        return i

    # 検索元と同一人物。検索元の画像 = (特徴量, 時刻, 顔の高さ)。追跡IDなら比較対象の画像そのもの（閾値ごとに gal_h で絞る）
    sources: list[SourceInfo] = []
    # 検索元が画像のとき (特徴量, 時刻, 顔の高さ, 画像表の番号 or -1)。None = 追跡ID（比較対象の画像を使う）
    src_imgs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = []
    same_text = ""
    skipped: list[str] = []                     # 検索元にできなかった追跡ID（閾値以上の採用画像が無い。複数選んだときだけ）
    if isinstance(source, (list, tuple)) or isinstance(source, TrackKey):
        picks = list(dict.fromkeys([source] if isinstance(source, TrackKey) else source))
        if not picks or not all(isinstance(k, TrackKey) for k in picks):
            raise ValueError("検索元の追跡IDを 1 つ以上選んでください")
        plan: list[tuple[int, list[int]]] = []      # (検索元の追跡ID, その同一人物の行の追跡ID)。検索元ごとに類似確率と同じく 1 追跡IDずつ
        for pk in picks:
            si = idx_of(pk)
            if si is None:
                if len(picks) == 1:
                    raise ValueError(f"検索元の追跡IDに{need}がありません: {pk.label()}")
                skipped.append(pk.label())         # 複数選んだときは、比べられる画像の無い検索元だけ飛ばして残りを算出する
                continue
            mine = [g for g in groups if pk in g]
            group = [i for i in dict.fromkeys(idx_of(k) for g in mine for k in g) if i is not None]
            if all_sources and len(picks) == 1:      # 以前の「同じ行の追跡IDをすべて検索元にする」（時刻順）
                members = sorted(dict.fromkeys([i for i in group if i != si] + [si]), key=lambda i: (tracks[i].first_time, i))
                plan += [(i, group) for i in members]
            else:
                plan.append((si, group))
        if not plan:
            raise ValueError(f"選んだ検索元の追跡IDのどれにも、{need}がありません: " + "、".join(skipped))
        for i, group in plan:
            t = tracks[i]
            own_times = [entry_seconds(e) for e in used if key_index[entry_key(e)] == i]
            sources.append(SourceInfo(label=t.label(), kind="track", track=i, camera_id=t.camera_id, track_id=t.track_id,
                                      video_name=t.video_name, time=float(np.median(own_times)) if own_times else None,
                                      same=[j for j in group if j != i]))
            src_imgs.append(None)
    else:
        src, own = _image_source(Path(source), gallery_dir, scanned, key_index)
        same = [i for i in dict.fromkeys(idx_of(k) for k in (same_line_keys or [])) if i is not None and i != own]
        same_text = format_groups([list(same_line_keys)]) if same_line_keys else ""
        if own is None:
            q_emb, _ = embed_entries(extractor, aligner, [src])
        else:       # 比較対象にある画像は、比較対象と同じ特徴量（キャッシュ）を使う
            q_emb, _ = embed_entries(extractor, aligner, [src], cache=cache)
        t = tracks[own] if own is not None else None
        label = f"画像 {Path(source).name}" + (f"（{t.camera_id} ID{t.track_id} の画像）" if t else "")
        sources.append(SourceInfo(label=label, kind="image", track=own, camera_id=t.camera_id if t else "",
                                  track_id=t.track_id if t else "", video_name=t.video_name if t else "",
                                  image_path=str(source), time=entry_seconds(src), same=same))
        src_imgs.append((q_emb, np.array([entry_seconds(src)]), np.array([_height(src)]), np.array([pool_index.get(id(src), -1)])))

    if dump_source_faces:
        progress("検索元の顔画像を出力中…")
        dump_dir = dump_source_faces_dir(pool, sources, tracks, gal_track)
        progress(f"検索元の顔画像を出力しました: {dump_dir}")

    blocks: dict[tuple[int, int], Block] = {}
    counts: dict[str, dict] = {}
    for ti, th in enumerate(thresholds):
        m = gal_h >= th
        counts[f"{th:g}"] = {"images": int(m.sum()), "tracks": int(len(np.unique(gal_track[m])))}
        g_ids = np.where(m)[0]
        g_emb, g_track, g_times = emb[m], gal_track[m], gal_times[m]
        for si, s in enumerate(sources):
            progress(f"スコアを算出中…（検索元 {si + 1}/{len(sources)}・{th:g}px 以上）")
            if src_imgs[si] is None:
                rows = np.where((gal_track == s.track) & m)[0]
                s_e, s_t, s_ids = emb[rows], gal_times[rows], rows
            else:
                q_emb, q_t, q_h, q_ids = src_imgs[si]
                ok = q_h >= th
                s_e, s_t, s_ids = q_emb[ok], q_t[ok], q_ids[ok]
            # 検索元の追跡ID（画像なら、その画像の追跡ID）は検索先に入れない
            blocks[(si, ti)] = compute_block(s_e, s_t, g_emb, g_track, g_times, merge_sec, exclude_track=s.track,
                                             src_ids=s_ids, gal_ids=g_ids)

    res = ScoreResult(gallery_dir=str(gallery_dir), created=datetime.now().strftime("%Y/%m/%d %H:%M:%S"),
                      feature_model=FEATURE_MODEL, landmark_model=LANDMARK_MODEL, adopt_text=adopt_text(thresholds),
                      topk_pcts=topk_pcts, merge_sec=float(merge_sec), thresholds=thresholds, tracks=tracks,
                      sources=sources, groups_text=format_groups(groups), same_text=same_text, counts=counts,
                      missing=missing, skipped_sources=skipped, img_track=gal_track, img_time=gal_times,
                      img_name=np.array([e.face_path.name for e in pool]), img_height=gal_h.astype(np.float32),
                      img_rel=np.array([os.path.relpath(e.face_path, gallery_dir) for e in pool]), blocks=blocks)
    out = save_result(out_path or default_result_path(gallery_dir), res)
    progress(f"算出結果を保存しました: {out}")
    return res, out
