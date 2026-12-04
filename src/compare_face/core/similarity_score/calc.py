r"""類似スコア算出の実行（GUI 非依存）。

比較対象フォルダの採用画像（類似確率と同じ採用基準: 骨格ルール・肩の逆転 < 0.10・両目間隔比・切り出し短辺）の特徴量を
CVLFace × RetinaFace-R50（類似確率と同じ）で出し、検索元 × 顔の高さの閾値（20 / 40 / 60px を超える画像）ごとに
検索先の追跡IDのスコアを出して算出結果ファイルに保存する。顔の高さの閾値は検索元・同一人物・他人の画像のすべてに当てる。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from ..report.cache import EmbeddingCache
from ..report.gallery import GalleryEntry, entry_seconds, in_excluded_dir, load_entry, scan_gallery
from ..report.gate import apply_gate_filter
from ..report.pipeline import _stats_note, embed_entries
from ..report.query_set import match_originals
from ..similarity_prob.compute import FEATURE_MODEL, LANDMARK_MODEL, load_models
from ..similarity_prob.spec import ADOPT_GATE, TrackKey, entry_key, format_groups
from .result import ScoreResult, SourceInfo, TrackInfo, default_result_path, save_result
from .scores import DEFAULT_MERGE_SEC, DEFAULT_TOPK_PCT, THRESHOLDS, Block, compute_block

ADOPT_TEXT = (f"{ADOPT_GATE.describe()}（類似確率と同じ）。顔の高さは列の閾値（{' / '.join(f'{t:g}' for t in THRESHOLDS)}px を超える画像）で、"
              "検索元・同一人物・他人の画像のすべてに同じ条件を当てる。顔の高さが記録されていない画像は通ったとみなす")


def _height(e: GalleryEntry) -> float:
    return float("inf") if e.face_height is None else float(e.face_height)


def _image_source(path: Path, gallery_dir: Path, allow: list[GalleryEntry], key_index: dict) -> tuple[GalleryEntry, int | None]:
    """検索元の顔画像を、比較対象の画像と同じ条件で扱う。戻り値: (使うエントリ, その画像の追跡IDの番号 or None)。
    比較対象に同じ画像（サイズ + MD5 が一致。検索元セットへのコピーも元の画像に結び付く）があれば、その画像の顔の高さ・採用判定・
    追跡IDを使い、追跡IDは検索先から外す（追跡IDを検索元にするときと同じ）。無ければ画像の json で採用基準を当てる。
    採用基準に外れる・無効・old フォルダの画像は検索元にしない（比較対象から外れる画像を検索元にだけ使わない）。"""
    if not path.is_file():
        raise ValueError(f"検索元の顔画像が見つかりません: {path}")
    orig = match_originals([path], allow).get(path)
    if orig is not None:
        if not orig.used:
            raise ValueError(f"検索元の顔画像は比較対象で使わない画像です（{orig.invalid_reason or orig.gate_excluded_reason}）。"
                             "採用基準を通る画像を選んでください")
        return orig, key_index.get(entry_key(orig))
    if in_excluded_dir(path.resolve(), gallery_dir.resolve()):
        raise ValueError("検索元の顔画像が old フォルダ（人が外した画像の置き場）の中にあります。比較対象で使わない画像は検索元にしません")
    e0 = load_entry(path)
    reason = "無効画像" if e0.invalid else ADOPT_GATE.reason(e0)
    if reason:
        raise ValueError(f"検索元の顔画像が採用基準に外れています（{e0.invalid_reason or reason}）。採用基準を通る画像を選んでください")
    return e0, None


def run_score_calc(gallery_dir: Path | str, source: TrackKey | Path | str, groups: list[list[TrackKey]] | None = None,
                   same_line_keys: list[TrackKey] | None = None, all_sources: bool = False,
                   topk_pct: float = DEFAULT_TOPK_PCT, merge_sec: float = DEFAULT_MERGE_SEC,
                   progress=lambda s: None, models=None, out_path: Path | str | None = None,
                   thresholds: tuple = THRESHOLDS) -> tuple[ScoreResult, Path]:
    """source = 検索元の追跡ID（TrackKey）または顔画像のパス。
    groups = 同一人物の追跡ID情報（1 行 1 名）。検索元が追跡IDのときは、検索元を含む行の追跡IDを同一人物（赤）にする。
    same_line_keys = 検索元が画像のときの、同一人物となるはずの追跡ID。
    all_sources = True なら、検索元（追跡ID）を含む行の追跡IDをすべて検索元にする（検索元ごとに縦に並べる）。
    戻り値: (算出結果, 保存したファイル)"""
    gallery_dir = Path(gallery_dir)
    if not gallery_dir.is_dir():
        raise ValueError(f"比較対象フォルダが見つかりません: {gallery_dir}")
    if merge_sec <= 0:
        raise ValueError("代表ベクトルのマージ単位（秒）は 0 より大きい値を指定してください")
    if not 0 < topk_pct <= 100:
        raise ValueError("上位k%平均の k は 0 より大きく 100 以下にしてください")
    groups = [list(g) for g in (groups or [])]
    thresholds = tuple(float(t) for t in thresholds)

    progress("比較対象フォルダを走査中…")
    allow = scan_gallery(gallery_dir)
    apply_gate_filter(allow, ADOPT_GATE)
    used = [e for e in allow if e.used]
    if not used:
        raise ValueError("比較対象フォルダに採用できる顔画像がありません")
    keys = sorted({entry_key(e) for e in used})
    key_index = {k: i for i, k in enumerate(keys)}
    first: dict[int, float] = {}
    for e in used:
        i = key_index[entry_key(e)]
        t = entry_seconds(e)
        first[i] = min(first.get(i, t), t)
    tracks = [TrackInfo(k.camera_id, k.video_name, k.track_id, first[i]) for i, k in enumerate(keys)]

    # 特徴量を出す画像 = 一番低い閾値を超える採用画像（追跡IDの番号順・時刻順に並べる）
    pool = sorted((e for e in used if _height(e) > min(thresholds)), key=lambda e: (key_index[entry_key(e)], entry_seconds(e), e.ts))
    if not pool:
        raise ValueError(f"顔の高さが {min(thresholds):g}px を超える採用画像がありません")
    extractor, aligner = models or load_models(progress, FEATURE_MODEL, LANDMARK_MODEL)
    cache = EmbeddingCache(gallery_dir, FEATURE_MODEL, LANDMARK_MODEL)
    cache.load()
    emb, stats = embed_entries(extractor, aligner, pool, lambda i, n: progress(f"顔特徴量を計算中… ({i}/{n})"), cache)
    cache.save()
    progress(f"顔特徴量: {len(pool)} 枚 / {_stats_note(stats, extractor.needs_landmarks)} / キャッシュ再利用 {cache.hits} 件・新規 {cache.misses} 件")
    gal_track = np.array([key_index[entry_key(e)] for e in pool], np.int32)
    gal_times = np.array([entry_seconds(e) for e in pool], np.float64)
    gal_h = np.array([_height(e) for e in pool], np.float64)

    missing: list[str] = []

    def idx_of(k: TrackKey) -> int | None:
        i = key_index.get(k)
        if i is None and k.label() not in missing:
            missing.append(k.label())
        return i

    # 検索元と同一人物。検索元の画像 = (特徴量, 時刻, 顔の高さ)。追跡IDなら比較対象の画像そのもの（閾値ごとに gal_h で絞る）
    sources: list[SourceInfo] = []
    src_imgs: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []    # None = 追跡ID（比較対象の画像を使う）
    same_text = ""
    if isinstance(source, TrackKey):
        si = idx_of(source)
        if si is None:
            raise ValueError(f"検索元の追跡IDに採用できる顔画像がありません: {source.label()}")
        mine = [g for g in groups if source in g]
        group = [i for i in dict.fromkeys(idx_of(k) for g in mine for k in g) if i is not None]
        members = ([i for i in group if i != si] + [si]) if all_sources else [si]
        members = sorted(dict.fromkeys(members), key=lambda i: (tracks[i].first_time, i))
        for i in members:
            t = tracks[i]
            own_times = [entry_seconds(e) for e in used if key_index[entry_key(e)] == i]
            sources.append(SourceInfo(label=t.label(), kind="track", track=i, camera_id=t.camera_id, track_id=t.track_id,
                                      video_name=t.video_name, time=float(np.median(own_times)) if own_times else None,
                                      same=[j for j in group if j != i]))
            src_imgs.append(None)
    else:
        src, own = _image_source(Path(source), gallery_dir, allow, key_index)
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
        src_imgs.append((q_emb, np.array([entry_seconds(src)]), np.array([_height(src)])))

    blocks: dict[tuple[int, int], Block] = {}
    counts: dict[str, dict] = {}
    for ti, th in enumerate(thresholds):
        m = gal_h > th
        counts[f"{th:g}"] = {"images": int(m.sum()), "tracks": int(len(np.unique(gal_track[m])))}
        g_emb, g_track, g_times = emb[m], gal_track[m], gal_times[m]
        for si, s in enumerate(sources):
            progress(f"スコアを算出中…（検索元 {si + 1}/{len(sources)}・{th:g}px 超）")
            if src_imgs[si] is None:
                rows = np.where((gal_track == s.track) & m)[0]
                s_e, s_t = emb[rows], gal_times[rows]
            else:
                q_emb, q_t, q_h = src_imgs[si]
                ok = q_h > th
                s_e, s_t = q_emb[ok], q_t[ok]
            # 検索元の追跡ID（画像なら、その画像の追跡ID）は検索先に入れない
            blocks[(si, ti)] = compute_block(s_e, s_t, g_emb, g_track, g_times, merge_sec, exclude_track=s.track)

    res = ScoreResult(gallery_dir=str(gallery_dir), created=datetime.now().strftime("%Y/%m/%d %H:%M:%S"),
                      feature_model=FEATURE_MODEL, landmark_model=LANDMARK_MODEL, adopt_text=ADOPT_TEXT,
                      topk_pct=float(topk_pct), merge_sec=float(merge_sec), thresholds=thresholds, tracks=tracks,
                      sources=sources, groups_text=format_groups(groups), same_text=same_text, counts=counts,
                      missing=missing, blocks=blocks)
    out = save_result(out_path or default_result_path(gallery_dir), res)
    progress(f"算出結果を保存しました: {out}")
    return res, out
