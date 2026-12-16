r"""類似スコア算出の実行（GUI 非依存）。

比較対象フォルダの採用画像（類似確率と同じ採用基準: 骨格ルール・肩の逆転 < 0.10・両目間隔比・切り出し短辺）の特徴量を
CVLFace × RetinaFace-R50（類似確率と同じ）で出し、検索元 × 顔の高さの閾値（既定は類似確率と同じ 40px 以上の 1 通り）ごとに
検索先の追跡IDのスコアと、画像ペア単位で出すための画像ペアの類似度を出して算出結果ファイルに保存する。
顔の高さの閾値は検索元・同一人物・他人の画像のすべてに当てる。
類似確率のレポート（similarity_prob.spec.TrackIndex）と同じく、顔画像の直上のフォルダの名前に全角文字を含む画像は比較対象外
（in_fullwidth_dir）。追跡IDの登場時刻（TrackInfo.first_time）も類似確率と同じく、その追跡IDの画像（採用基準・顔の高さに外れる画像も
含む。old・全角フォルダは除く）の最早の時刻。
顔の縦横比率（min_aspect。画面のチェックで使う。既定は使わない）: 顔枠（YOLO の顔検出 box）の 横÷縦 が min_aspect 未満の画像を
使わない（顔の高さと同じく、検索元・同一人物・他人の画像のすべてに当てる）。顔の幅・高さが記録されていない画像は通ったとみなす。
検索先を Excel の人物にする（target_book。画面のチェックで使う。既定は比較対象フォルダの全追跡ID）: 検証用人物の一覧
（検証用人物の洗い出し【統合】.xlsx）の追跡IDと、検索元・同一人物に入れた追跡IDだけを検索先にする。
追跡IDごとのスコアは検索先どうしで影響し合わないので、全追跡IDで算出してから検索先を絞る（検索先の値は全追跡IDのときと
ビット単位で同じ。順位と総数だけが変わる）。画像表は全追跡IDの画像のまま。
"""
from __future__ import annotations

import math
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
from .mask import masked_profile_ids
from .person_book import read_person_book
from .result import ScoreResult, SourceInfo, TrackInfo, default_result_path, save_result
from .scores import DEFAULT_MERGE_SEC, DEFAULT_TOPK_PCTS, THRESHOLDS, Block, check_topk_pcts, compute_block

DEFAULT_MIN_ASPECT = 0.48         # 顔の縦横比率（顔枠の 横÷縦）の下限の既定（画面でチェックを入れたときの初期値）


MASK_PROFILE_TEXT = ("マスク着用の横顔画像（両目のランドマークが両方は検出されていない画像のうち、マスク判定モデル "
                     "models\\det_mask\\det_mask.pt でマスク着用と判定した画像）は使わない")


def adopt_text(thresholds=THRESHOLDS, min_aspect: float | None = None, exclude_masked_profile: bool = False) -> str:
    th = " / ".join(f"{t:g}" for t in thresholds)
    height = f"{th}px 以上の画像だけを使い（類似確率と同じ）" if len(thresholds) == 1 else f"列の閾値（{th}px 以上の画像）で"
    aspect = "" if min_aspect is None else f"顔の縦横比率（顔枠の横÷縦）は {min_aspect:g} 以上の画像だけを使い、"
    recorded = "顔の高さ" if min_aspect is None else "顔の高さ・幅"
    return (f"{ADOPT_GATE.describe()}（類似確率と同じ）。顔の高さは {height}、{aspect}"
            f"検索元・同一人物・他人の画像のすべてに同じ条件を当てる。{recorded}が記録されていない画像は通ったとみなす。"
            "old フォルダと、顔画像の直上のフォルダ名に全角文字を含む画像は使わない（類似確率と同じ）"
            + (f"。{MASK_PROFILE_TEXT}" if exclude_masked_profile else ""))


ADOPT_TEXT = adopt_text()


def _height(e: GalleryEntry) -> float:
    return float("inf") if e.face_height is None else float(e.face_height)


def _aspect(e: GalleryEntry) -> float:
    """顔枠の 横÷縦（幅・高さが記録されていなければ inf = 通ったとみなす）。"""
    if e.face_width is None or e.face_height is None or float(e.face_height) <= 0:
        return float("inf")
    return float(e.face_width) / float(e.face_height)


def check_min_aspect(value) -> float | None:
    """顔の縦横比率の下限（None / 空 = 使わない）。0 より大きい数でなければ ValueError。"""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        v = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):         # 設定ファイルの壊れた値（リストなど）も ValueError にする
        raise ValueError(f"顔の縦横比率は数で指定してください（例: {DEFAULT_MIN_ASPECT:g}）: {value}") from None
    if not (v > 0 and math.isfinite(v)):
        raise ValueError(f"顔の縦横比率は 0 より大きい数で指定してください（例: {DEFAULT_MIN_ASPECT:g}）: {value}")
    return v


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


def dump_faces_dir(pool: list[GalleryEntry], sources: list[SourceInfo], tracks: list[TrackInfo],
                   gal_track: np.ndarray, all_keys: list[TrackKey] | None = None, min_height: float | None = None,
                   base: Path | None = None) -> Path:
    r"""検索元・検索対象の特徴量抽出に使った顔画像（pool = 採用基準・顔の高さを通った画像）を
    debug\debug_pic\(タイムスタンプ)\(カメラID)_(映像ファイル)_(追跡ID) にコピーする。戻り値: タイムスタンプのフォルダ。
    まったく同じ画像（参照元のファイルが同じ）は 1 回だけ出す。検索元の顔画像（1 枚）が比較対象の画像なら、その追跡IDの画像として
    出す済みなので出さず、比較対象に無い画像だけ画像名のフォルダに出す。
    あわせて debug\debug_pic\(タイムスタンプ).log に 全追跡IDの個数・有効な顔画像が 1 件でもある追跡IDの数・有効な顔画像の数・
    追跡IDごとの有効な顔画像の数を書く（有効 = 採用基準と顔の高さを通り、特徴量抽出に使った画像。all_keys = old・全角フォルダを除く全追跡ID）。"""
    root = (base or PROJECT_ROOT / "debug" / "debug_pic") / datetime.now().strftime("%Y%m%d_%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    done: set[Path] = set()

    def copy(f: Path, folder: str) -> None:
        key = f.resolve()
        if key in done:
            return
        done.add(key)
        out = root / _safe_name(folder)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out / f.name)

    for e, ti in zip(pool, gal_track):
        t = tracks[int(ti)]
        copy(e.face_path, f"{t.camera_id}_{t.video_name}_{t.track_id}")
    for s in sources:
        if s.kind == "image" and s.image_path and s.track is None:
            copy(Path(s.image_path), Path(s.image_path).stem)
    counts: dict[TrackKey, int] = {k: 0 for k in (all_keys or [])}
    for ti in gal_track:
        t = tracks[int(ti)]
        k = TrackKey(t.camera_id, t.video_name, t.track_id)
        counts[k] = counts.get(k, 0) + 1
    lines = [f"作成日時: {datetime.now():%Y/%m/%d %H:%M:%S}",
             f"有効な顔画像の条件: 採用基準を通り、顔の高さ {min_height:g}px 以上（特徴量抽出に使った画像）" if min_height is not None
             else "有効な顔画像の条件: 採用基準を通り、顔の高さの閾値を通った画像（特徴量抽出に使った画像）",
             f"全追跡IDの個数: {len(counts)}",
             f"有効な顔画像が 1 件でもある追跡IDの数: {sum(1 for n in counts.values() if n > 0)}",
             f"有効な顔画像の数: {len(gal_track)}",
             "追跡IDごとの有効な顔画像の数:"]
    lines += [f"  {k.camera_id}_{k.video_name}_{k.track_id}: {n}" for k, n in sorted(counts.items(), key=lambda kv: (kv[0].camera_id, kv[0].video_name, kv[0].track_id))]
    root.with_name(root.name + ".log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def run_score_calc(gallery_dir: Path | str, source: TrackKey | Path | str, groups: list[list[TrackKey]] | None = None,
                   same_line_keys: list[TrackKey] | None = None, all_sources: bool = False,
                   topk_pcts=DEFAULT_TOPK_PCTS, merge_sec: float = DEFAULT_MERGE_SEC,
                   progress=lambda s: None, models=None, out_path: Path | str | None = None,
                   thresholds: tuple = THRESHOLDS, min_aspect: float | None = None,
                   target_book: Path | str | None = None,
                   dump_faces: bool = False, exclude_masked_profile: bool = False) -> tuple[ScoreResult, Path]:
    """source = 検索元の追跡ID（TrackKey）、その一覧（list[TrackKey]。選んだ順に 1 つずつ検索元にする）、または顔画像のパス。
    検索元ごとの値は、その追跡ID 1 つだけを検索元にしたとき（類似確率と同じ使い方）と同じ（検索元どうしは混ざらない）。
    groups = 同一人物の追跡ID情報（1 行 1 名）。検索元が追跡IDのときは、検索元を含む行の追跡IDを同一人物（赤）にする。
    same_line_keys = 検索元が画像のときの、同一人物となるはずの追跡ID。
    all_sources = True（検索元が追跡ID 1 つのときだけ）なら、検索元を含む行の追跡IDをすべて検索元にする（以前の使い方）。
    topk_pcts = 上位k%平均の k（3 つ。互いに違う値）。
    min_aspect = 顔の縦横比率（顔枠の 横÷縦）の下限。これ未満の画像は検索元・同一人物・他人のすべてで使わない（None = 使わない）。
    target_book = 検証用人物の一覧（Excel）のパス。渡すと、その一覧の追跡IDと、検索元・同一人物（追跡IDなら groups、
    顔画像なら same_line_keys）の追跡IDだけを検索先にする（None = 比較対象フォルダの全追跡ID）。
    exclude_masked_profile = True なら、マスク着用の横顔画像（両目のランドマークが両方は検出されていない かつ マスク判定モデルで
    マスク着用）を不採用（算出対象外）にする（検索元・同一人物・他人のすべて）。
    戻り値: (算出結果, 保存したファイル)"""
    gallery_dir = Path(gallery_dir)
    if not gallery_dir.is_dir():
        raise ValueError(f"比較対象フォルダが見つかりません: {gallery_dir}")
    if merge_sec <= 0:
        raise ValueError("代表ベクトルのマージ単位（秒）は 0 より大きい値を指定してください")
    topk_pcts = check_topk_pcts(topk_pcts)
    min_aspect = check_min_aspect(min_aspect)
    groups = [list(g) for g in (groups or [])]
    thresholds = tuple(float(t) for t in thresholds)
    book_keys: set[TrackKey] | None = None
    if target_book is not None:          # 時間のかかる走査の前に読む（無い・読めない・追跡IDが無いなら止める）
        book = read_person_book(target_book)
        book_keys = {t.key for p in book.values() for t in p.tracks}
        if not book_keys:
            raise ValueError(f"検証用人物の一覧（{Path(target_book).name}）に追跡IDがありません")

    masked_ids: set[int] = set()         # マスク着用の横顔として不採用にする画像（id(entry)）

    def fits(e: GalleryEntry) -> bool:
        """比べる画像か（顔の高さが一番低い閾値以上、縦横比率を使うときはその下限以上、マスク着用の横顔でない）。"""
        return (_height(e) >= min(thresholds) and (min_aspect is None or _aspect(e) >= min_aspect)
                and id(e) not in masked_ids)

    progress("比較対象フォルダを走査中…")
    # 類似確率（TrackIndex）と同じく、顔画像の直上のフォルダ名に全角文字を含む画像は比較対象外
    scanned = scan_gallery(gallery_dir)
    allow = [e for e in scanned if not in_fullwidth_dir(e.face_path, gallery_dir)]
    apply_gate_filter(allow, ADOPT_GATE)
    used = [e for e in allow if e.used]
    if not used:
        raise ValueError("比較対象フォルダに採用できる顔画像がありません")
    if exclude_masked_profile:      # 両目が両方は検出されていない画像だけをマスク判定する（判定は顔の高さ・縦横比率で絞ってから）
        cand = [e for e in used if _height(e) >= min(thresholds) and (min_aspect is None or _aspect(e) >= min_aspect)]
        progress("マスク着用の横顔画像を判定中…")
        masked_ids = masked_profile_ids(cand, lambda i, n: progress(f"マスク着用の横顔画像を判定中… ({i}/{n})"))
        progress(f"マスク着用の横顔画像として不採用: {len(masked_ids)} 枚")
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
    # （縦横比率を使うときは、その下限以上の画像があること）
    usable = {entry_key(e) for e in used if fits(e)}
    aspect_need = "" if min_aspect is None else f"・縦横比率 {min_aspect:g} 以上"
    need = f"顔の高さ {min(thresholds):g}px 以上{aspect_need}{'・マスク着用の横顔でない' if exclude_masked_profile else ''}の採用画像"          # メッセージ用
    # 検索元の追跡IDが 1 つも使えないなら、時間のかかる特徴量の計算の前に止める
    image_mode = not isinstance(source, (TrackKey, list, tuple))
    picks0 = [] if image_mode else [source] if isinstance(source, TrackKey) else list(source)
    if picks0 and all(isinstance(k, TrackKey) for k in picks0) and all(k not in usable for k in picks0):
        raise ValueError((f"検索元の追跡IDに{need}がありません: " if len(picks0) == 1 else
                          f"選んだ検索元の追跡IDのどれにも、{need}がありません: ") + "、".join(k.label() for k in picks0))
    # 検索元が顔画像なら、使える画像か（採用基準・縦横比率）もここで確かめる（比較対象で使わない画像は検索元にもしない）
    img_src: tuple[GalleryEntry, int | None] | None = None
    if image_mode:
        img_src = _image_source(Path(source), gallery_dir, scanned, key_index)
        if min_aspect is not None and _aspect(img_src[0]) < min_aspect:
            raise ValueError(f"検索元の顔画像は顔の縦横比率（顔枠の横÷縦 {_aspect(img_src[0]):.3f}）が {min_aspect:g} 未満です。"
                             "比較対象で使わない画像は検索元にしません")
        if exclude_masked_profile and masked_profile_ids([img_src[0]]):
            raise ValueError("検索元の顔画像はマスク着用の横顔画像（不採用）です。比較対象で使わない画像は検索元にしません")

    # 検索先を Excel の人物にするとき: 一覧の追跡ID + 同一人物・検索元に入れた追跡ID（同一人物の順位を出すので一覧に無くても入れる。
    # 検索元の追跡IDは、ほかの検索元の検索先にもする = 役割によって追跡IDの扱いを変えない）。顔画像のときの同一人物は same_line_keys
    tgt_keys: set[TrackKey] | None = None
    target_text = ""
    if book_keys is not None:
        named = set(same_line_keys or []) if image_mode else {k for g in groups for k in g} | set(picks0)
        tgt_keys = book_keys | named
        found = {k for k in tgt_keys if k in usable}
        own = set(picks0) if not image_mode else {keys[img_src[1]]} if img_src[1] is not None else set()
        if not found or (len(found) == 1 and found <= own):      # 検索元自身しか無い = どの検索元にも検索先が無い
            raise ValueError(f"検証用人物の一覧（{Path(target_book).name}）と同一人物の追跡IDに、検索元自身のほかに{need}のある追跡IDがありません")
        people = sum(1 for p in book.values() if p.tracks)
        extra, lost = named - book_keys, tgt_keys - usable
        target_text = (f"{Path(target_book).name} の {people} 人の追跡ID（{len(book_keys):,} 件）"
                       + (f"と、同一人物・検索元に入れたそれ以外の追跡ID（{len(extra):,} 件）" if extra else "")
                       + "だけ。比較対象フォルダのほかの追跡IDは使わない"
                       + (f"（このうち {len(lost):,} 件は比較対象フォルダに{need}が無いので入らない）" if lost else ""))

    # 特徴量を出す画像 = 一番低い閾値以上の採用画像（追跡IDの番号順・時刻順に並べる）。この並びが画像表（画像ペアの画像の番号）
    # 検索先を絞るときも全追跡IDで算出してから絞る（絞ってから計算すると類似度の行列の形が変わり、float32 の丸めがわずかに変わる）
    pool = sorted((e for e in used if fits(e)), key=lambda e: (key_index[entry_key(e)], entry_seconds(e), e.ts))
    if not pool:
        raise ValueError(f"顔の高さが {min(thresholds):g}px 以上{aspect_need}の採用画像がありません")
    extractor, aligner = models or load_models(progress, FEATURE_MODEL, LANDMARK_MODEL)
    cache = EmbeddingCache(gallery_dir, FEATURE_MODEL, LANDMARK_MODEL)
    cache.load()
    emb, stats = embed_entries(extractor, aligner, pool, lambda i, n: progress(f"顔特徴量を計算中… ({i}/{n})"), cache)
    cache.save()
    progress(f"顔特徴量: {len(pool)} 枚 / {_stats_note(stats, extractor.needs_landmarks)} / キャッシュ再利用 {cache.hits} 件・新規 {cache.misses} 件")
    gal_track = np.array([key_index[entry_key(e)] for e in pool], np.int32)
    gal_times = np.array([entry_seconds(e) for e in pool], np.float64)
    gal_h = np.array([_height(e) for e in pool], np.float64)
    # 検索先にする追跡ID（画像数・追跡ID数を数える。None = 全追跡ID）
    tgt_idx = None if tgt_keys is None else {key_index[k] for k in tgt_keys if k in key_index}
    is_tgt = np.ones(len(pool), bool) if tgt_idx is None else np.isin(gal_track, list(tgt_idx))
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
        src, own = img_src                       # 特徴量の計算の前に確かめた検索元の画像
        same =[i for i in dict.fromkeys(idx_of(k) for k in (same_line_keys or [])) if i is not None and i != own]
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

    if dump_faces:
        progress("検索元・検索対象の顔画像を出力中…")
        dump_dir = dump_faces_dir(pool, sources, tracks, gal_track, sorted({entry_key(e) for e in allow}, key=lambda k: (k.camera_id, k.video_name, k.track_id)), min(thresholds))
        progress(f"検索元・検索対象の顔画像を出力しました: {dump_dir}")

    blocks: dict[tuple[int, int], Block] = {}
    counts: dict[str, dict] = {}
    for ti, th in enumerate(thresholds):
        m = gal_h >= th
        mt = m & is_tgt                 # 検索先の画像（画像数・追跡ID数は検索先の数）
        counts[f"{th:g}"] = {"images": int(mt.sum()), "tracks": int(len(np.unique(gal_track[mt])))}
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
            b = compute_block(s_e, s_t, g_emb, g_track, g_times, merge_sec, exclude_track=s.track, src_ids=s_ids, gal_ids=g_ids)
            blocks[(si, ti)] = b if tgt_idx is None else b.restrict(tgt_idx, gal_track)

    res = ScoreResult(gallery_dir=str(gallery_dir), created=datetime.now().strftime("%Y/%m/%d %H:%M:%S"),
                      feature_model=FEATURE_MODEL, landmark_model=LANDMARK_MODEL, adopt_text=adopt_text(thresholds, min_aspect, exclude_masked_profile),
                      topk_pcts=topk_pcts, merge_sec=float(merge_sec), thresholds=thresholds, min_aspect=min_aspect,
                      target_text=target_text, tracks=tracks,
                      sources=sources, groups_text=format_groups(groups), same_text=same_text, counts=counts,
                      missing=missing, skipped_sources=skipped, img_track=gal_track, img_time=gal_times,
                      img_name=np.array([e.face_path.name for e in pool]), img_height=gal_h.astype(np.float32),
                      img_rel=np.array([os.path.relpath(e.face_path, gallery_dir) for e in pool]), blocks=blocks)
    out = save_result(out_path or default_result_path(gallery_dir), res)
    progress(f"算出結果を保存しました: {out}")
    return res, out
