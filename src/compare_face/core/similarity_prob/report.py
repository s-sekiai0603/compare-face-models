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
from .logistic import probability as logistic_probability
from .chart import probability_chart, save_png
from .compute import embed_tracks, load_models
from .ini_io import ProbParams, default_ini_path, read_ini, write_ini
from .spec import TrackIndex, TrackKey, entry_key, parse_group

ALL_LABEL = "全カメラ"

# 追跡ID（の組合せ）単位の確率の算出方法
METHOD_MEAN_SIM = "mean_sim"     # 画像ペアのコサイン類似度の平均 → その 1 つの値から確率
METHOD_MEAN_PROB = "mean_prob"   # 画像ペアごとに確率を出し、追跡ID単位に合成（平均）
TOP_N = 10                # カメラIDごとのチャートの右に出す、確率が上位の比較対象の件数
TOP_N_ALL = 50           # 「全カメラ」のチャートの右に出す件数
SOURCE_FACE_MAX = 10      # 比較元の追跡IDの顔画像として貼る最大枚数（多いときは等間隔に間引く）
TOP_SIM_RATIO2 = 0.5       # 「上位 50% の平均」の割合（一覧シートの列）
TOP_SIM_RATIO = 0.7        # 「上位 70% の平均」の割合（画像ペアを類似度の高い順に並べた上位）
TOP_FACE_MAX = 5          # 上位の比較対象 1 件あたりに貼る顔画像の最大枚数
# 類似度 → 確率のモデル
MODEL_BETA = "beta"              # Beta 分布の尤度比
MODEL_LOGISTIC = "logistic"      # ロジスティック回帰（類似度のみ）
MODEL_LABELS = {MODEL_BETA: "Beta 分布の尤度比", MODEL_LOGISTIC: "ロジスティック回帰（類似度のみ）"}
METHOD_LABELS = {METHOD_MEAN_SIM: "コサイン類似度の平均から算出", METHOD_MEAN_PROB: "画像ペアごとの確率を合成（平均）"}


@dataclass
class ReportRow:
    key: TrackKey
    first_time: float
    n_images: int
    mean_sim: float
    max_sim: float
    prob: float
    is_same: bool
    min_sim: float = 0.0
    median_sim: float = 0.0
    top_mean_sim: float = 0.0   # 画像ペアの類似度の上位 TOP_SIM_RATIO の平均
    top2_mean_sim: float = 0.0  # 画像ペアの類似度の上位 TOP_SIM_RATIO2 の平均
    top_prob: float = 0.0       # 上位 TOP_SIM_RATIO 平均類似度から出した確率
    top2_prob: float = 0.0      # 上位 TOP_SIM_RATIO2 平均類似度から出した確率
    n_pairs: int = 0            # 画像ペア数（比較元の画像数 × 追跡IDの画像数）
    prob_beta: float | None = None       # Beta 尤度比での確率（prob と同じ算出方法。比較用）
    prob_logistic: float | None = None   # ロジスティック回帰での確率（ini に無ければ None）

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


def top_ratio_mean(sims, ratio: float = TOP_SIM_RATIO) -> float:
    """類似度を高い順に並べた上位 ratio（切り上げ、最低 1 件）の平均。"""
    s = np.sort(np.asarray(sims, np.float64).ravel())[::-1]
    return float(s[:max(int(np.ceil(len(s) * ratio)), 1)].mean())


def prob_funcs(params: ProbParams) -> dict:
    """モデル名 → 類似度（スカラー or 配列）から確率を返す関数（事前確率は params.prior）。ロジスティック回帰は ini にあるときだけ。"""
    fs = {MODEL_BETA: lambda s: probability(s, params.same, params.diff, params.prior)}
    if params.logistic is not None:
        fs[MODEL_LOGISTIC] = lambda s: logistic_probability(s, params.logistic, params.prior)
    return fs


def compute_rows(index: TrackIndex, params: ProbParams, source_emb: np.ndarray, embs: dict[TrackKey, np.ndarray],
                 same_keys: set[TrackKey], exclude: TrackKey | None, method: str = METHOD_MEAN_SIM,
                 model: str = MODEL_BETA) -> list[ReportRow]:
    if method not in METHOD_LABELS:
        raise ValueError(f"確率の算出方法が不明です: {method}")
    fs = prob_funcs(params)
    if model not in fs:
        raise ValueError("ini にロジスティック回帰のパラメータがありません。類似確率パラメータ算出画面で算出し直してください"
                         if model == MODEL_LOGISTIC else f"確率のモデルが不明です: {model}")
    f = fs[model]

    def per_track(fn, sims) -> float:
        return float(np.mean(fn(sims.ravel()))) if method == METHOD_MEAN_PROB else float(fn(float(sims.mean())))

    rows = []
    for k, e in embs.items():
        if exclude is not None and k == exclude:
            continue
        sims = source_emb @ e.T
        m = float(sims.mean())
        prob = per_track(f, sims)
        t1, t2 = top_ratio_mean(sims), top_ratio_mean(sims, TOP_SIM_RATIO2)
        rows.append(ReportRow(k, index.first_time.get(k, 0.0), e.shape[0], m, float(sims.max()), prob, k in same_keys,
                              float(sims.min()), float(np.median(sims)), t1, t2,
                              float(f(t1)), float(f(t2)), int(sims.size),
                              per_track(fs[MODEL_BETA], sims), per_track(fs[MODEL_LOGISTIC], sims) if MODEL_LOGISTIC in fs else None))
    return sorted(rows, key=lambda r: (r.first_time, r.key))


def report_filename(now: datetime) -> str:
    return f"類似確率レポート_{now:%Y%m%d}_{now:%H%M%S}.xlsx"


def run_similarity_report(gallery_dir: Path | str, source: TrackKey | Path | str, params: ProbParams | None = None,
                          groups: list[list[TrackKey]] | None = None, same_line: str = "", prior: float | None = None,
                          progress=lambda s: None, models=None, out_dir: Path | str | None = None,
                          method: str = METHOD_MEAN_SIM, model: str = MODEL_BETA):
    """source = 追跡ID（TrackKey）または顔画像のパス。
    groups: 同一人物の追跡ID情報（レポート画面の一覧。出力時に ini へ書き戻す）。None なら ini の内容。
    method: 追跡ID単位の確率の算出方法（METHOD_MEAN_SIM / METHOD_MEAN_PROB）。
    model: 類似度 → 確率のモデル（MODEL_BETA / MODEL_LOGISTIC）。レポートの確率はこのモデルの値。一覧シートには両方の確率を出す。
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
    rows = compute_rows(index, params, source_emb, embs, same_keys, exclude, method, model)
    scopes: dict[str, list[ReportRow]] = {}
    for cam in sorted({r.key.camera_id for r in rows}, key=str.lower):
        scopes[cam] = [r for r in rows if r.key.camera_id == cam]
    scopes[ALL_LABEL] = rows
    stats = {name: stats_of(rs) for name, rs in scopes.items()}

    # Excel に貼る顔画像: 比較元（追跡IDの採用画像 / 指定した顔画像 1 枚）と、各スコープの確率上位の比較対象
    source_faces = _sample([e.face_path for e in index.entries_of(exclude)], SOURCE_FACE_MAX) if exclude is not None else [Path(source)]
    faces = {r.key: _sample([e.face_path for e in index.entries_of(r.key)], TOP_FACE_MAX)
             for name, rs in scopes.items() for r in top_rows(rs, top_n(name))}

    write_ini(ini, params)  # 追加・削除した同一人物の追跡ID情報を次回起動時の既定に残す
    out = Path(out_dir or gallery_dir) / report_filename(datetime.now())
    progress("チャートを作成し Excel に出力中…")
    write_excel(out, src_label, params, scopes, stats, same_keys, method, source_faces, faces, model)
    progress(f"出力しました: {out}")
    return out, stats, scopes


def top_n(scope: str) -> int:
    """チャートの右に出す上位の件数（全カメラだけ多い）。"""
    return TOP_N_ALL if scope == ALL_LABEL else TOP_N


def top_rows(rows: list[ReportRow], n: int = TOP_N) -> list[ReportRow]:
    """確率が高い順に上位 n 件（同率は登場の早い順）。"""
    return sorted(rows, key=lambda r: (-r.prob, r.first_time, r.key))[:n]


def _sample(items: list, n: int) -> list:
    """n 件を超えるときは等間隔に n 件へ間引く。"""
    if len(items) <= n:
        return list(items)
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)] if n > 1 else items[:1]


def _col_px(ws, col: int) -> int:
    from openpyxl.utils import get_column_letter
    w = ws.column_dimensions[get_column_letter(col)].width
    return int((w if w else 8.43) * 7 + 5)


def _add_faces(ws, tmp: Path, paths: list, col: int, row: int, height: int, gap: int = 4) -> int:
    """顔画像を横に並べて貼る（col・row は 1 始まりのセル、height は表示の高さ px）。貼った枚数を返す。
    列幅を超える分は次の列へ送る（アンカーのオフセットは列幅を超えられないため）。"""
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
    from openpyxl.drawing.xdr import XDRPositiveSize2D
    from openpyxl.utils.units import pixels_to_EMU
    from PIL import Image as PILImage

    n, x = 0, 4
    for p in paths:
        try:
            with PILImage.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
                dw = max(round(w * height / h), 1)
                im = im.resize((dw * 2, height * 2))          # 表示の 2 倍で保存（拡大しても荒れない程度）
                f = tmp / f"face_{len(list(tmp.iterdir()))}.jpg"
                im.save(f, quality=90)
        except (OSError, ValueError):
            continue
        c, off = col, x
        while off >= _col_px(ws, c):
            off -= _col_px(ws, c)
            c += 1
        img = XLImage(str(f))
        img.width, img.height = dw, height
        img.anchor = OneCellAnchor(_from=AnchorMarker(col=c - 1, colOff=pixels_to_EMU(off), row=row - 1, rowOff=pixels_to_EMU(2)),
                                   ext=XDRPositiveSize2D(pixels_to_EMU(dw), pixels_to_EMU(height)))
        ws.add_image(img)
        x += dw + gap
        n += 1
    return n


def write_excel(path: Path, src_label: str, params: ProbParams, scopes: dict[str, list[ReportRow]], stats: dict,
                same_keys: set[TrackKey], method: str = METHOD_MEAN_SIM, source_faces: list | None = None,
                faces: dict | None = None, model: str = MODEL_BETA) -> None:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font

    wb = Workbook()
    ws = wb.active
    ws.title = "サマリ"
    ws["A1"] = "類似確率レポート"
    ws["A1"].font = Font(bold=True, size=14)
    info = [("比較元", src_label), ("特徴量モデル", params.feature_model), ("ランドマークモデル", params.landmark_model),
            ("事前確率", round(params.prior, 6)), ("確率の算出方法", METHOD_LABELS[method]), ("確率のモデル", MODEL_LABELS[model]),
            ("Beta(同一)", f"α={params.same.alpha:.4f}, β={params.same.beta:.4f} (n={params.same.n})"),
            ("Beta(別人)", f"α={params.diff.alpha:.4f}, β={params.diff.beta:.4f} (n={params.diff.n})")]
    if params.logistic is not None:
        lg = params.logistic
        info.append(("ロジスティック回帰", f"w={lg.w:.4f}, b={lg.b:.4f} (同一 {lg.n_same} / 別人 {lg.n_diff}、学習時の事前確率 {lg.prior_train:.4f})"))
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
        tdir = Path(tmp.name)
        row = r0 + len(scopes) + 2
        if source_faces:      # 比較元の顔画像
            ws.cell(row, 1, "比較元の顔画像").font = Font(bold=True)
            ws.row_dimensions[row + 1].height = 80          # pt（約 107px。顔画像の高さ 100px）
            _add_faces(ws, tdir, source_faces, 1, row + 1, 100)
            row += 3
        else:
            row += 1
        faces = faces or {}
        for name, rs in scopes.items():
            fig = probability_chart(name if name == ALL_LABEL else f"カメラ {name}", rs, stats[name], src_label)
            png = tdir / f"chart_{len(list(tdir.iterdir()))}.png"
            save_png(fig, png)
            ws.cell(row, 1, f"チャート: {name}").font = Font(bold=True)
            img = XLImage(str(png))
            img.width, img.height = 880, 480
            ws.add_image(img, f"A{row + 1}")
            # チャートの右（H 列）に、確率が上位の比較対象（カメラID/動画ファイル名/追跡ID・確率・顔画像）
            n_top = top_n(name)
            ws.cell(row, 8, f"確率 上位 {n_top} 件").font = Font(bold=True)
            for k, r in enumerate(top_rows(rs, n_top)):
                tr = row + 1 + 3 * k
                c = ws.cell(tr, 8, f"{k + 1}位  {r.label}  確率 {r.prob:.4f}" + ("  （同一人物として指定）" if r.is_same else ""))
                c.font = Font(bold=r.is_same, color="D62728" if r.is_same else "000000")
                ws.cell(tr + 1, 8, f"類似度  最大 {r.max_sim:.3f} / 最小 {r.min_sim:.3f} / 平均 {r.mean_sim:.3f} / "
                                   f"上位{TOP_SIM_RATIO:.0%}平均 {r.top_mean_sim:.3f} / 中央値 {r.median_sim:.3f}（画像ペア {r.n_pairs}）").font = Font(size=9)
                ws.row_dimensions[tr].height = 18
                ws.row_dimensions[tr + 1].height = 15
                ws.row_dimensions[tr + 2].height = 38        # pt（約 51px。顔画像の高さ 46px）
                _add_faces(ws, tdir, faces.get(r.key, []), 8, tr + 2, 46)
            row += 3 * n_top + 2
        ls = wb.create_sheet("一覧")
        for j, h in enumerate(["カメラID", "動画ファイル", "追跡ID", "登場時刻(最早)", "画像数", "同一人物指定", "平均類似度",
                                  f"上位{TOP_SIM_RATIO:.0%}平均類似度", f"上位{TOP_SIM_RATIO2:.0%}平均類似度", "最大類似度", "確率",
                                  f"上位{TOP_SIM_RATIO:.0%}平均類似度の確率", f"上位{TOP_SIM_RATIO2:.0%}平均類似度の確率",
                                  "確率(Beta)", "確率(ロジスティック回帰)"], 1):
            ls.cell(1, j, h).font = Font(bold=True)
        for i, r in enumerate(scopes[ALL_LABEL], 2):
            t = datetime.fromtimestamp(r.first_time).strftime("%Y/%m/%d %H:%M:%S") if r.first_time > 1e9 else f"{r.first_time:.1f}s"
            for j, v in enumerate([r.key.camera_id, r.key.video_name + ".mp4", r.key.track_id, t, r.n_images,
                                   "○" if r.is_same else "", r.mean_sim, r.top_mean_sim, r.top2_mean_sim, r.max_sim, r.prob, r.top_prob, r.top2_prob, r.prob_beta, r.prob_logistic], 1):
                c = ls.cell(i, j, v)
                if isinstance(v, float):
                    c.number_format = "0.0000"
        for col, w in zip("ABCDEFGHIJKLMNO", (10, 26, 10, 22, 8, 12, 12, 18, 18, 12, 10, 22, 22, 12, 22)):
            ls.column_dimensions[col].width = w
        ls.freeze_panes = "A2"
        path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)  # 画像は保存時に読まれるので、保存が終わるまで PNG を消さない
    finally:
        tmp.cleanup()
