r"""類似確率レポート出力（確率レポート出力フェーズ）の実行（GUI 非依存）。

比較元（追跡ID または 顔画像 1 枚）× 比較対象フォルダの各追跡ID について、画像ペアの類似度の平均から尤度比 → 確率を出し、
カメラごと + 全体のチャート（matplotlib の PNG）を貼った Excel を比較対象フォルダ直下に出す。
"""
from __future__ import annotations

import statistics
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ..report.gallery import GalleryEntry, entry_seconds, load_entry
from .beta import probability
from .chart import probability_chart, save_png
from .compute import embed_tracks, load_models
from .ini_io import ProbParams, default_ini_path, read_ini, write_ini
from .spec import TrackIndex, TrackKey, entry_key, parse_group

ALL_LABEL = "全カメラ"


@dataclass
class ReportRow:
    key: TrackKey
    first_time: float
    n_images: int
    mean_sim: float
    max_sim: float
    prob: float
    is_same: bool

    @property
    def label(self) -> str:
        return f"{self.key.camera_id}/{self.key.video_name}.mp4/{self.key.track_id}"


def stats_of(rows: list[ReportRow]) -> dict:
    """最高・最低・平均・中央値（全ポイント）と、グレー（同一人物指定でない）の最高確率。"""
    if not rows:
        return {"max": None, "min": None, "mean": None, "median": None, "gray_max": None}
    p = [r.prob for r in rows]
    g = [r.prob for r in rows if not r.is_same]
    return {"max": max(p), "min": min(p), "mean": float(np.mean(p)), "median": float(statistics.median(p)),
            "gray_max": max(g) if g else None}


def compute_rows(index: TrackIndex, params: ProbParams, source_emb: np.ndarray, embs: dict[TrackKey, np.ndarray],
                 same_keys: set[TrackKey], exclude: TrackKey | None) -> list[ReportRow]:
    rows = []
    for k, e in embs.items():
        if exclude is not None and k == exclude:
            continue
        sims = source_emb @ e.T
        m = float(sims.mean())
        rows.append(ReportRow(k, index.first_time.get(k, 0.0), e.shape[0], m, float(sims.max()),
                              float(probability(m, params.same, params.diff, params.prior)), k in same_keys))
    return sorted(rows, key=lambda r: (r.first_time, r.key))


def report_filename(now: datetime) -> str:
    return f"類似確率レポート_{now:%Y%m%d}_{now:%H%M%S}.xlsx"


def run_similarity_report(gallery_dir: Path | str, source: TrackKey | Path | str, params: ProbParams | None = None,
                          groups: list[list[TrackKey]] | None = None, same_line: str = "", prior: float | None = None,
                          progress=lambda s: None, models=None, out_dir: Path | str | None = None):
    """source = 追跡ID（TrackKey）または顔画像のパス。
    groups: 同一人物の追跡ID情報（レポート画面の一覧。出力時に ini へ書き戻す）。None なら ini の内容。
    same_line: 比較元が画像のときに同一人物となるはずの追跡ID（1 行）。比較元が追跡IDのときは groups のうち比較元を含む行が同一人物。
    戻り値: (出力 Excel のパス, {スコープ名: 統計}, スコープ名 → [ReportRow])"""
    gallery_dir = Path(gallery_dir)
    ini = default_ini_path(gallery_dir)
    params = params or read_ini(ini)
    if groups is not None:
        params.groups = [list(g) for g in groups]
    if prior is not None:
        params.prior = float(prior)
    progress("比較対象フォルダを走査中…")
    index = TrackIndex(gallery_dir)
    if not index.tracks:
        raise ValueError("比較対象フォルダに採用できる顔画像がありません")
    models = models or load_models(progress)

    exclude: TrackKey | None = None
    if isinstance(source, TrackKey):
        exclude = index.canonical(source) or source
        if not index.entries_of(exclude):
            raise ValueError(f"比較元の追跡IDに採用できる顔画像がありません: {source.label()}")
        same_keys = {k for g in params.groups if exclude in g for k in g if k != exclude}
        src_label = exclude.label()
        embs = embed_tracks(index, list(index.tracks), progress, models)
        source_emb = embs[exclude]
    else:
        e0: GalleryEntry = load_entry(Path(source))
        same_keys = set(parse_group(same_line)) if same_line.strip() else set()
        src_label = f"画像 {Path(source).name}"
        embs = embed_tracks(index, list(index.tracks), progress, models)
        from ..report.pipeline import embed_entries
        extractor, aligner = models
        source_emb, _ = embed_entries(extractor, aligner, [e0])
    same_keys = {index.canonical(k) or k for k in same_keys}

    progress("確率を算出中…")
    rows = compute_rows(index, params, source_emb, embs, same_keys, exclude)
    scopes: dict[str, list[ReportRow]] = {}
    for cam in sorted({r.key.camera_id for r in rows}, key=str.lower):
        scopes[cam] = [r for r in rows if r.key.camera_id == cam]
    scopes[ALL_LABEL] = rows
    stats = {name: stats_of(rs) for name, rs in scopes.items()}

    write_ini(ini, params)  # 追加・削除した同一人物の追跡ID情報を次回起動時の既定に残す
    out = Path(out_dir or gallery_dir) / report_filename(datetime.now())
    progress("チャートを作成し Excel に出力中…")
    write_excel(out, src_label, params, scopes, stats, same_keys)
    progress(f"出力しました: {out}")
    return out, stats, scopes


def write_excel(path: Path, src_label: str, params: ProbParams, scopes: dict[str, list[ReportRow]], stats: dict,
                same_keys: set[TrackKey]) -> None:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font

    wb = Workbook()
    ws = wb.active
    ws.title = "サマリ"
    ws["A1"] = "類似確率レポート"
    ws["A1"].font = Font(bold=True, size=14)
    info = [("比較元", src_label), ("特徴量モデル", params.feature_model), ("ランドマークモデル", params.landmark_model),
            ("事前確率", round(params.prior, 6)),
            ("Beta(同一)", f"α={params.same.alpha:.4f}, β={params.same.beta:.4f} (n={params.same.n})"),
            ("Beta(別人)", f"α={params.diff.alpha:.4f}, β={params.diff.beta:.4f} (n={params.diff.n})")]
    for i, (a, b) in enumerate(info, 3):
        ws.cell(i, 1, a).font = Font(bold=True)
        ws.cell(i, 2, b)
    r0 = 3 + len(info) + 1
    for j, h in enumerate(["チャート", "件数", "最高確率", "最低確率", "平均確率", "確率中央値", "グレー最高確率", "赤ポイント(同一人物指定)"], 1):
        c = ws.cell(r0, j, h)
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center")
    for i, (name, rs) in enumerate(scopes.items(), r0 + 1):
        s = stats[name]
        reds = " / ".join(f"{r.label}: {r.prob:.4f}" for r in rs if r.is_same)
        for j, v in enumerate([name, len(rs), s["max"], s["min"], s["mean"], s["median"], s["gray_max"], reds], 1):
            c = ws.cell(i, j, v)
            if isinstance(v, float):
                c.number_format = "0.0000"
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 36
    for col in "CDEFG":
        ws.column_dimensions[col].width = 14
    ws.column_dimensions["H"].width = 70

    tmp = tempfile.TemporaryDirectory()
    try:
        row = r0 + len(scopes) + 3
        for name, rs in scopes.items():
            fig = probability_chart(name if name == ALL_LABEL else f"カメラ {name}", rs, stats[name], src_label)
            png = Path(tmp.name) / f"chart_{len(list(Path(tmp.name).iterdir()))}.png"
            save_png(fig, png)
            ws.cell(row, 1, f"チャート: {name}").font = Font(bold=True)
            img = XLImage(str(png))
            img.width, img.height = 880, 480
            ws.add_image(img, f"A{row + 1}")
            row += 27
        ls = wb.create_sheet("一覧")
        for j, h in enumerate(["カメラID", "動画ファイル", "追跡ID", "登場時刻(最早)", "画像数", "平均類似度", "最大類似度", "確率", "同一人物指定"], 1):
            ls.cell(1, j, h).font = Font(bold=True)
        for i, r in enumerate(scopes[ALL_LABEL], 2):
            t = datetime.fromtimestamp(r.first_time).strftime("%Y/%m/%d %H:%M:%S") if r.first_time > 1e9 else f"{r.first_time:.1f}s"
            for j, v in enumerate([r.key.camera_id, r.key.video_name + ".mp4", r.key.track_id, t, r.n_images,
                                   r.mean_sim, r.max_sim, r.prob, "○" if r.is_same else ""], 1):
                c = ls.cell(i, j, v)
                if isinstance(v, float):
                    c.number_format = "0.0000"
        for col, w in zip("ABCDEFGHI", (10, 26, 10, 22, 8, 12, 12, 10, 12)):
            ls.column_dimensions[col].width = w
        ls.freeze_panes = "A2"
        path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)  # 画像は保存時に読まれるので、保存が終わるまで PNG を消さない
    finally:
        tmp.cleanup()
