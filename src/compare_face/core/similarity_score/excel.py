r"""類似スコアレポート（Excel）の書き出し。

シート: 条件 / サマリ / 平均値 / 中央値 / 上位k%平均 / 代表ベクトル（分布図）/ 一覧（図のデータ）/ 図の補助 / 類似度データ
- 分布図のシートは、行 = 検索元 × 検索先が映ったカメラ（カメラIDの大きい順。段ごとに地の色を変える）、列 = 顔の高さの閾値
  （20 / 40 / 60px 超。40px の列を赤枠で囲む）。図は Excel のグラフ（散布図）で、点は「一覧」、線・2 位の点は「図の補助」を参照する。
- 上位k%平均は、条件シートの k のセル（名前 TOPK_PCT）を参照する数式で出す。組の類似度を高い順に足した累積和を「類似度データ」
  に置き、k% の組の数の位置の累積和 ÷ 組の数で求める（scores.topk_count と同じ切り上げ）。k を書き換えると一覧・サマリ・図が変わる。
  累積和は 1 列に約 105 万までなので、列を分けて置く（検索先 1 つぶんは列をまたがない）。それでも収まらない（MAX_DATA_COLS 列を
  超える）ときは、出力時の k で計算した値を書く（Excel 上では k を変えられない）。
- openpyxl は数式の計算結果を書かないので、保存後に数式セルへ計算済みの値を入れる（保護ビューでも値と図が見えるように）。
  開いたときは fullCalcOnLoad で Excel が計算し直す。「類似度データ」は行数が多いので、保存後に XML を直接書く。
"""
from __future__ import annotations

import math
import os
import re
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from openpyxl import Workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.layout import Layout, ManualLayout
from openpyxl.chart.marker import Marker
from openpyxl.chart.series import SeriesLabel, StrRef
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.chart.axis import ChartLines
from openpyxl.chart.data_source import NumFmt
from openpyxl.chart.text import RichText
from openpyxl.drawing.line import LineProperties
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, TwoCellAnchor
from openpyxl.drawing.text import CharacterProperties, Paragraph, ParagraphProperties
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.units import pixels_to_EMU
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation

from .result import ScoreResult
from .scores import CHART_METHODS, METHODS, rank_among_others

MAX_DATA_ROWS = 1_048_576 - 1           # 類似度データの 1 列に置ける数（1 行目は見出し）
MAX_DATA_COLS = 4                       # 類似度データの列の数の上限（約 420 万。これを超えるとファイル・メモリが大きすぎるので k は固定にする）
FRAME_TH = 40.0                         # 赤枠で囲む閾値の列
SHEET_COND, SHEET_SUM, SHEET_LIST, SHEET_AUX, SHEET_DATA = "条件", "サマリ", "一覧", "図の補助", "類似度データ"
SHEET_OF = {"mean": "平均値", "median": "中央値", "topk": "上位k%平均", "rep": "代表ベクトル"}
K_CELL = "$B$3"                         # 条件シートの k のセル
K_NAME = "TOPK_PCT"

INK, INK2, GRID, OTHER, ACCENT = "0B0B0B", "52514E", "D9D9D9", "A5A5A5", "E34948"
GRAY_LINE, RED = "A6A6A6", "FF0000"
CAM_FILLS = ["E4DFEC", "FCE4D6", "E2EFDA", "DDEBF7", "FFF2CC", "EDEDED", "D9E1F2", "F8CBAD"]   # 段の地の色（Cam4→Cam1 の順に紫・橙・緑・青）
SAME_MARKERS = [("circle", "●", 7), ("diamond", "◆", 8), ("triangle", "▲", 7), ("square", "■", 6), ("x", "×", 7), ("star", "★", 8)]
HEAD_FILL = PatternFill("solid", fgColor="FF305496")
K_FILL = PatternFill("solid", fgColor="FFFFF2CC")
BAD_FILL = PatternFill("solid", fgColor="FFF8CBAD")
GOOD_FILL = PatternFill("solid", fgColor="FFC6EFCE")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
TOP_LEFT = Alignment(horizontal="left", vertical="top", wrap_text=True)
PT = 12700                              # 1pt（EMU）
BAND_PT = 96                            # 分布図の段の行の高さ（pt）
DIST_LAYOUT = (0.085, 0.07, 0.895, 0.72)   # グラフの内側の枠（左, 上, 幅, 高さ。グラフ全体に対する割合）
EXCEL_EPOCH = datetime(1899, 12, 30)
LIST_HEADS = ["検索元", "閾値", "カメラID", "動画", "追跡ID", "登場時刻", "同一人物", "検索元の画像数", "検索先の画像数", "組数",
              "最大値", "平均値", "中央値", "上位k%平均", "代表ベクトル", "代表ベクトルの組数", "類似度データの行", "類似度データの列"]
LIST_COL = {"max": "K", "mean": "L", "median": "M", "topk": "N", "rep": "O"}
METHOD_NOTE = {
    "max": "検索元の画像 N 枚 × 検索先の追跡IDの画像 M 枚の N×M 組の類似度の最大（以前の分布図と同じ値。比べるために一覧・サマリに出す）",
    "mean": "N×M 組の類似度の平均",
    "median": "N×M 組の類似度の中央値",
    "topk": "N×M 組を類似度の高い順に並べ、上位 k% の組（組数 × k ÷ 100 を切り上げ、最低 1 組）の平均。k = 100 なら平均値、k が小さいほど最大値に近づく",
    "rep": "検索元・検索先それぞれの画像を時刻順に「マージ単位」秒ずつまとめ（先頭の画像から数え、区間を過ぎた次の画像から次のまとまり。"
           "外見識別（D:\\tools\\verify_appearnce_reid）の特徴量マージと同じ）、特徴量を平均して L2 正規化した代表ベクトルどうしの類似度の最大",
}


# ---- 書式の部品 ----
def _side(style=None, color=GRAY_LINE) -> Side:
    return Side(style=style, color=f"FF{color}") if style else Side()


def _ln(color=None, pt=1.0, dash=None, cap=None) -> LineProperties:
    if color is None:
        return LineProperties(noFill=True)
    return LineProperties(solidFill=color, w=round(pt * PT), prstDash=dash, cap=cap)


def _text_props(size, color=INK, bold=False) -> RichText:
    cp = CharacterProperties(sz=round(size * 100), solidFill=color, b=bold)
    return RichText(p=[Paragraph(pPr=ParagraphProperties(defRPr=cp), endParaRPr=cp, r=[])])


def _fmt_k(k: float) -> str:
    return f"{k:g}"


class _TimeAxis:
    """横軸（時刻）。ファイル名の日時が読めれば Excel の日時（日単位の通し番号）、読めなければ映像内経過秒を日単位にしたもの。"""
    UNITS = (60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 604800)

    def __init__(self, secs):
        secs = [float(s) for s in secs if s is not None]
        self.absolute = bool(secs) and all(s > 1e9 for s in secs)
        xs = [self.x(s) * 86400 for s in secs] or [0.0, 3600.0]
        lo, hi = min(xs), max(xs)
        unit = next((u for u in self.UNITS if (hi - lo) / u <= 10), self.UNITS[-1])
        a, b = math.floor(lo / unit) * unit, math.ceil(hi / unit) * unit
        if b <= a:
            b = a + unit
        self.lo, self.hi, self.unit = a / 86400, b / 86400, unit / 86400
        same_day = self.absolute and math.floor(self.lo) == math.floor(self.hi - 1e-9)
        self.axis_fmt = ("h:mm" if same_day else "m/d h:mm") if self.absolute else "[h]:mm"
        self.cell_fmt = "yyyy/mm/dd hh:mm:ss" if self.absolute else "[h]:mm:ss"
        self.text_fmt = "h:mm" if self.absolute else "[h]:mm"

    def x(self, sec: float) -> float:
        if self.absolute:
            return (datetime.fromtimestamp(sec) - EXCEL_EPOCH).total_seconds() / 86400
        return float(sec) / 86400

    def hm(self, sec: float) -> str:
        """Excel の TEXT(x, text_fmt) と同じ文字（時の 0 埋めなし）。"""
        if self.absolute:
            d = datetime.fromtimestamp(sec)
            return f"{d.hour}:{d.minute:02d}"
        s = int(sec)                    # TEXT(x,"[h]:mm") と同じく切り捨て
        return f"{s // 3600}:{s % 3600 // 60:02d}"


def _scatter(ax: _TimeAxis, y0: float, y1: float) -> ScatterChart:
    c = ScatterChart()
    c.scatterStyle = "lineMarker"
    c.legend = None
    c.roundedCorners = False
    c.visible_cells_only = False                                    # 一覧をフィルタしても点を消さない
    c.graphical_properties = GraphicalProperties(noFill=True, ln=_ln())    # 地はセルの色を見せる
    c.plot_area.graphicalProperties = GraphicalProperties(noFill=True, ln=_ln())
    c.layout = Layout(manualLayout=ManualLayout(layoutTarget="inner", xMode="edge", yMode="edge", x=DIST_LAYOUT[0], y=DIST_LAYOUT[1],
                                                w=DIST_LAYOUT[2], h=DIST_LAYOUT[3]))
    c.x_axis.axPos = "b"
    for axis, lo, hi, unit, fmt in ((c.x_axis, ax.lo, ax.hi, ax.unit, ax.axis_fmt), (c.y_axis, y0, y1, 0.25, "General")):
        axis.delete = False
        axis.scaling.min, axis.scaling.max = lo, hi
        axis.majorUnit = unit
        axis.numFmt = NumFmt(formatCode=fmt, sourceLinked=False)
        axis.majorTickMark = axis.minorTickMark = "none"
        axis.tickLblPos = "low"
        axis.majorGridlines = ChartLines(spPr=GraphicalProperties(ln=_ln(GRID, 0.5)))
        axis.spPr = GraphicalProperties(ln=_ln())
        axis.txPr = _text_props(7, INK2)
    return c


def _series(chart, xref: Reference, yref: Reference, title=None, title_ref: str | None = None, line=None, marker=None, label=None):
    """散布図に系列を足す。line = (色, 太さ pt[, 破線]) / None = 線なし。marker = (記号, 大きさ, 塗り, 枠) / None = 点なし（塗り None = 白抜き）。
    title_ref = 系列名にするセル（"'シート'!$A$1"）。label = 系列名をデータラベルとして出す位置。"""
    s = Series(yref, xref, title=title)
    if title_ref:
        s.tx = SeriesLabel(strRef=StrRef(title_ref))
    s.smooth = False
    s.spPr = GraphicalProperties(ln=_ln(*line) if line else _ln())
    if marker:
        sym, size, fill, edge = marker
        s.marker = Marker(symbol=sym, size=size)
        s.marker.spPr = (GraphicalProperties(solidFill=fill, ln=_ln(edge, 0.75)) if fill
                         else GraphicalProperties(noFill=True, ln=_ln(edge, 1.25)))
    else:
        s.marker = Marker(symbol="none")
    if label:
        s.dLbls = DataLabelList(dLblPos=label, showLegendKey=False, showVal=False, showCatName=False, showSerName=True,
                                showPercent=False, showBubbleSize=False, txPr=_text_props(7.5, INK, bold=True))
    chart.series.append(s)


def _place(ws, chart, c0: int, r0: int, c1: int, r1: int, pad=(3, 2)) -> None:
    """グラフをセルの範囲に合わせて置く（0 始まりの列・行。左上 = (c0, r0) から pad px、右下 = (c1, r1) の左上）。"""
    a = TwoCellAnchor()
    a._from = AnchorMarker(col=c0, colOff=pixels_to_EMU(pad[0]), row=r0, rowOff=pixels_to_EMU(pad[1]))
    a.to = AnchorMarker(col=c1, colOff=0, row=r1, rowOff=0)
    chart.anchor = a
    ws.add_chart(chart)


def _legend_text(items) -> CellRichText:
    blocks = [TextBlock(InlineFont(sz=10, b=True), "凡例: ")]
    for sym, color, text in items:
        blocks += [TextBlock(InlineFont(color=f"FF{color}", sz=10, b=True), sym), TextBlock(InlineFont(color=f"FF{INK}", sz=10), f" {text}　　")]
    return CellRichText(blocks)


def _q(sheet: str) -> str:
    return "'" + sheet.replace("'", "''") + "'"


def _topk_n(r: int) -> str:
    """一覧の行 r の上位 k% の組の数（scores.topk_count と同じ）。"""
    return f"MIN($J{r},MAX(1,ROUNDUP(ROUND($J{r}*{K_NAME}/100,9),0)))"


# ---- 本体 ----
class _Writer:
    def __init__(self, res: ScoreResult, k: float, result_path: str, formula: bool):
        self.res, self.k, self.result_path, self.formula = res, float(k), result_path, formula
        self.cams = res.camera_order()
        self.band_of = {c: i for i, c in enumerate(self.cams)}
        self.cached: dict[str, dict[str, object]] = {}
        secs = [s.time for s in res.sources if s.time is not None]
        for b in res.blocks.values():
            secs += [float(t) for t in b.times]
        self.ax = _TimeAxis(secs)
        lows = [-0.25]
        for b in res.blocks.values():
            if len(b.targets):
                lows += [float(np.min(b.values(m, k))) for m in CHART_METHODS]
        self.y0, self.y1 = min(-0.25, math.floor(min(lows) * 4) / 4), 1.0
        self.wb = Workbook()
        self.rows_per_col = MAX_DATA_ROWS
        self.data_cols: list[list[np.ndarray]] = [[]]      # 類似度データの列ごとの累積和（検索先 1 つぶんを列をまたがずに置く）

    def cache(self, ws, coord: str, value) -> None:
        self.cached.setdefault(ws.title, {})[coord] = value

    def band(self, ti_track: int) -> int:
        return self.band_of[self.res.tracks[ti_track].camera_id]

    # ---- 一覧（図のデータ） ----
    def build_list(self) -> None:
        res, k = self.res, self.k
        ws = self.wb.create_sheet(SHEET_LIST)
        self.ls = ws
        widths = [26, 8, 9, 18, 8, 19, 8, 9, 9, 9, 9, 9, 9, 11, 11, 10, 12, 10]
        for j, (h, w) in enumerate(zip(LIST_HEADS, widths), 1):
            c = ws.cell(1, j, h)
            c.font, c.fill, c.alignment = Font(bold=True, color="FFFFFFFF"), HEAD_FILL, CENTER
            ws.column_dimensions[get_column_letter(j)].width = w
        if self.formula:
            ws["N1"] = f'="上位"&{K_NAME}&"%平均"'
            self.cache(ws, "N1", f"上位{_fmt_k(k)}%平均")
        ws.row_dimensions[1].height = 30
        ws.freeze_panes = "A2"
        r, data_row = 2, 2
        self.layout: dict[tuple[int, int], dict] = {}
        for si, src in enumerate(res.sources):
            same = res.same_set(si)
            for ti, th in enumerate(res.thresholds):
                blk = res.block(si, ti)
                vals = {m: blk.values(m, k) for m in METHODS}
                cs = blk.cumsums() if self.formula else None
                idx = range(len(blk.targets))
                others = sorted((i for i in idx if int(blk.targets[i]) not in same), key=lambda i: (self.band(blk.targets[i]), blk.times[i], i))
                sames = sorted((i for i in idx if int(blk.targets[i]) in same), key=lambda i: (self.band(blk.targets[i]), blk.times[i], i))
                lay = {"rows": {}, "band_others": {}, "others": None, "vals": vals}
                r_first = r
                for i in others + sames:
                    t = res.tracks[int(blk.targets[i])]
                    n_pairs = int(blk.offsets[i + 1] - blk.offsets[i])
                    tid = int(t.track_id) if t.track_id.isdigit() and str(int(t.track_id)) == t.track_id else t.track_id   # "007" は文字のまま
                    if self.formula and data_row + n_pairs - 1 > self.rows_per_col + 1:     # この列に入りきらなければ次の列
                        self.data_cols.append([])
                        data_row = 2
                    data_col = get_column_letter(len(self.data_cols))
                    row = [src.label, f"{th:g}px 超", t.camera_id, t.video_name, tid, self.ax.x(blk.times[i]),
                           "○" if int(blk.targets[i]) in same else "", blk.n_src, int(blk.n_tgt[i]), n_pairs,
                           float(vals["max"][i]), float(vals["mean"][i]), float(vals["median"][i]), float(vals["topk"][i]),
                           float(vals["rep"][i]), int(blk.n_src_rep) * int(blk.n_tgt_rep[i]),
                           data_row if self.formula else None, data_col if self.formula else None]
                    for j, v in enumerate(row, 1):
                        if v is not None:
                            ws.cell(r, j, v)
                    ws.cell(r, 6).number_format = self.ax.cell_fmt
                    for col in "KLMNO":
                        ws[f"{col}{r}"].number_format = "0.0000"
                    if self.formula:
                        n = _topk_n(r)
                        ws[f"N{r}"] = f"=INDEX({_q(SHEET_DATA)}!${data_col}:${data_col},$Q{r}+{n}-1)/{n}"
                        self.cache(ws, f"N{r}", float(vals["topk"][i]))
                        a, b = int(blk.offsets[i]), int(blk.offsets[i + 1])
                        self.data_cols[-1].append(cs[a:b])
                        data_row += n_pairs
                    lay["rows"][i] = r
                    r += 1
                if others:
                    lay["others"] = (r_first, r_first + len(others) - 1)
                    rr = r_first
                    for bnd in range(len(self.cams)):
                        cnt = sum(1 for i in others if self.band(blk.targets[i]) == bnd)
                        if cnt:
                            lay["band_others"][bnd] = (rr, rr + cnt - 1, [i for i in others if self.band(blk.targets[i]) == bnd])
                            rr += cnt
                lay["others_idx"] = others
                lay["same_idx"] = sames
                self.layout[(si, ti)] = lay
        self.n_list_rows = r - 2
        self.n_data = sum(len(c) for col in self.data_cols for c in col) if self.formula else 0

    # ---- 図の補助（このカメラの他人の最高・平均・検索元の時刻） ----
    def build_aux(self) -> None:
        res = self.res
        ws = self.wb.create_sheet(SHEET_AUX)
        self.aux = ws
        heads = ["方法", "検索元", "閾値", "カメラ", "横軸の左", "横軸の右", "他人の最高", "他人の最高", "他人の平均", "他人の平均",
                 "他人の最高の時刻", "他人の最高の追跡ID", "ラベル", "他人の数", "検索元の時刻", "検索元の時刻", "縦軸の下", "縦軸の上"]
        for j, h in enumerate(heads, 1):
            c = ws.cell(1, j, h)
            c.font, c.fill, c.alignment = Font(bold=True, color="FFFFFFFF"), HEAD_FILL, CENTER
            ws.column_dimensions[get_column_letter(j)].width = 12
        ws.column_dimensions["B"].width = 26
        ws.column_dimensions["M"].width = 22
        ws.freeze_panes = "A2"
        h = 2
        self.aux_row: dict[tuple[str, int, int, int], int] = {}
        for m in CHART_METHODS:
            col = LIST_COL[m]
            for si, src in enumerate(res.sources):
                for ti, th in enumerate(res.thresholds):
                    lay = self.layout[(si, ti)]
                    blk = res.block(si, ti)
                    v = lay["vals"][m]
                    for bnd, cam in enumerate(self.cams):
                        for j, val in enumerate([METHODS[m], src.label, f"{th:g}px 超", cam, self.ax.lo, self.ax.hi], 1):
                            ws.cell(h, j, val)
                        bo = lay["band_others"].get(bnd)
                        if bo:
                            a, b, ids = bo
                            arr = np.array([v[i] for i in ids])
                            imax = int(np.argmax(arr))
                            mx, mean = float(arr[imax]), float(arr.mean())
                            t_mx = float(blk.times[ids[imax]])
                            tid = res.tracks[int(blk.targets[ids[imax]])].track_id
                            label = f"他人の最高 ID{tid} {self.ax.hm(t_mx)}"
                            ws.cell(h, 14, len(ids))
                            if self.formula and m == "topk":
                                rng = f"{_q(SHEET_LIST)}!${col}${a}:${col}${b}"
                                cells = {"G": f"=MAX({rng})", "H": f"=G{h}", "I": f"=AVERAGE({rng})", "J": f"=I{h}",
                                         "K": f"=INDEX({_q(SHEET_LIST)}!$F${a}:$F${b},MATCH(G{h},{rng},0))",
                                         "L": f'="ID"&INDEX({_q(SHEET_LIST)}!$E${a}:$E${b},MATCH(G{h},{rng},0))',
                                         "M": f'="他人の最高 "&L{h}&" "&TEXT(K{h},"{self.ax.text_fmt}")'}
                                vals = {"G": mx, "H": mx, "I": mean, "J": mean, "K": self.ax.x(t_mx), "L": f"ID{tid}", "M": label}
                                for cl, f in cells.items():
                                    ws[f"{cl}{h}"] = f
                                    self.cache(ws, f"{cl}{h}", vals[cl])
                            else:
                                for cl, val in zip("GHIJKLM", (mx, mx, mean, mean, self.ax.x(t_mx), f"ID{tid}", label)):
                                    ws[f"{cl}{h}"] = val
                            ws[f"K{h}"].number_format = self.ax.cell_fmt
                        if src.track is not None and src.time is not None and src.camera_id == cam:
                            for cl, val in zip("OPQR", (self.ax.x(src.time), self.ax.x(src.time), self.y0, self.y1)):
                                ws[f"{cl}{h}"] = val
                        for cl in "EFOP":
                            ws[f"{cl}{h}"].number_format = self.ax.cell_fmt
                        self.aux_row[(m, si, ti, bnd)] = h
                        h += 1

    # ---- 分布図のシート ----
    def legend_items(self) -> list:
        n_same = max((len(v) for si in range(len(self.res.sources)) for v in self.same_by_band(si).values()), default=0)
        syms = "".join(s[1] for s in SAME_MARKERS[:max(1, min(n_same, len(SAME_MARKERS)))])
        return [(syms, ACCENT, "同一人物の追跡ID（カメラごとに時刻の早い順）"), ("┆", ACCENT, "検索元（検索元のため記載なし）"),
                ("●", OTHER, "他人の追跡ID"), ("○", INK, "このカメラの他人の最高値"), ("- -", INK2, "このカメラの他人の最高類似度"),
                ("···", INK2, "このカメラの他人すべての平均")]

    def same_by_band(self, si: int) -> dict[int, list[tuple[int, int, bool]]]:
        """検索元 si の同一人物の追跡ID（検索元自身も含む）を段ごとに時刻の早い順に [(tracks の添字, 記号の番号, 検索元か)]。
        記号は検索元自身も数えた順で決めるので、どの検索元の行でも同じ追跡IDは同じ記号になる（閾値にもよらない）。"""
        src = self.res.sources[si]
        members = set(src.same) | ({src.track} if src.track is not None else set())
        out: dict[int, list[tuple[int, int, bool]]] = {}
        for t in sorted(members, key=lambda t: (self.res.tracks[t].first_time, t)):
            lst = out.setdefault(self.band_of[self.res.tracks[t].camera_id], [])
            lst.append((t, len(lst), t == src.track))
        return out

    def method_sheet(self, m: str) -> None:
        res = self.res
        ws = self.wb.create_sheet(SHEET_OF[m])
        n_th = len(res.thresholds)
        last_col = 5 + 4 * n_th
        for j, w in enumerate([3.125, 15.125, 9, 8, 13] + [13, 13, 13, 21] * n_th, 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        title = f"類似スコアの分布図（{METHODS[m]}・顔画像のサイズ閾値ごと）"
        if m == "topk" and self.formula:
            ws["B1"] = f'="類似スコアの分布図（上位"&{K_NAME}&"%平均・顔画像のサイズ閾値ごと）"'
            self.cache(ws, "B1", f"類似スコアの分布図（上位{_fmt_k(self.k)}%平均・顔画像のサイズ閾値ごと）")
        else:
            ws["B1"] = title.replace("上位k%", f"上位{_fmt_k(self.k)}%") if m == "topk" else title
        ws["B1"].font = Font(bold=True, size=14)
        ws["B2"] = f"モデル：{res.feature_model}（{res.landmark_model}）"
        ws["B2"].font = Font(bold=True, size=12)
        ws.merge_cells(start_row=2, start_column=6, end_row=2, end_column=last_col)
        ws.cell(2, 6, _legend_text(self.legend_items())).alignment = Alignment(vertical="center")
        ws.row_dimensions[1].height = 24
        ws.row_dimensions[2].height = 20
        hr = 3
        ws.cell(hr, 2, "検索元")
        ws.merge_cells(start_row=hr, start_column=3, end_row=hr, end_column=5)
        ws.cell(hr, 3, "検索先が映った\nカメラ")
        for ti, th in enumerate(res.thresholds):
            c0 = 6 + 4 * ti
            ws.merge_cells(start_row=hr, start_column=c0, end_row=hr, end_column=c0 + 3)
            ws.cell(hr, c0, f"{th:g}px < 画像（総追跡ID数：{res.counts.get(f'{th:g}', {}).get('tracks', 0):,}）")
        for j in range(2, last_col + 1):
            c = ws.cell(hr, j)
            c.font, c.alignment = Font(bold=True, size=11), CENTER
        ws.row_dimensions[hr].height = 63.95
        r = hr + 1
        block_starts = []
        for si, src in enumerate(res.sources):
            same_band = self.same_by_band(si)
            r0 = r
            block_starts.append(r0)
            for bnd, cam in enumerate(self.cams):
                fill = PatternFill("solid", fgColor=f"FF{CAM_FILLS[bnd % len(CAM_FILLS)]}")
                ws.row_dimensions[r].height = BAND_PT
                ws.merge_cells(start_row=r, start_column=3, end_row=r, end_column=5)
                blocks = [TextBlock(InlineFont(b=True, sz=11), cam)]
                for t, n, is_src in same_band.get(bnd, []):
                    tr = res.tracks[t]
                    if is_src:
                        blocks += [TextBlock(InlineFont(b=True, sz=10, color=f"FF{ACCENT}"), "\n┆"),
                                   TextBlock(InlineFont(sz=10), f" ID{tr.track_id}（{self.ax.hm(tr.first_time)}）\n（検索元のため比較なし）")]
                    else:
                        blocks += [TextBlock(InlineFont(b=True, sz=10, color=f"FF{ACCENT}"), "\n" + SAME_MARKERS[n % len(SAME_MARKERS)][1]),
                                   TextBlock(InlineFont(sz=10), f" ID{tr.track_id}（{self.ax.hm(tr.first_time)}）")]
                ws.cell(r, 3, CellRichText(blocks)).alignment = CENTER
                for j in range(3, last_col + 1):
                    ws.cell(r, j).fill = fill
                for ti in range(n_th):
                    c0 = 6 + 4 * ti
                    blk = res.block(si, ti)
                    if blk.n_src == 0:
                        ws.cell(r, c0, f"検索元に {res.thresholds[ti]:g}px を超える画像が無いので比べられない").alignment = CENTER
                        continue
                    _place(ws, self.band_chart(m, si, ti, bnd, same_band.get(bnd, [])), c0 - 1, r - 1, c0 + 3, r)
                r += 1
            ws.merge_cells(start_row=r0, start_column=2, end_row=r - 1, end_column=2)
            ws.cell(r0, 2, self.source_text(src)).alignment = CENTER
        last = r - 1
        self.table_borders(ws, hr, last, block_starts, last_col)
        r = last + 2
        notes = [f"スコア（{METHODS[m]}）: {METHOD_NOTE[m]}" + (f"。k は「条件」シートの B3（今は {_fmt_k(self.k)}%）"
                                                              if m == "topk" else ""),
                 "列 = 顔の高さの閾値（その高さを超える画像だけを、検索元・同一人物・他人のすべてで使う）。総追跡ID数 = その閾値を超える画像のある追跡ID"
                 "（検索元・同一人物を含む）。1 点 = 検索先の追跡ID 1 つ。横 = 追跡IDの登場時刻（閾値を超える画像の最早）、縦 = スコア",
                 "段 = 検索先が映ったカメラ。○ = そのカメラの他人の追跡IDの中でスコアが一番高いもの、破線 = そのスコア、点線 = そのカメラの他人すべての平均。"
                 "赤の縦の点線 = 検索元の追跡IDの時刻（自分とは比べないので点は無い）"]
        if m == "rep":
            notes.append(f"代表ベクトルのマージ単位: {res.merge_sec:g} 秒")
        for t in notes:
            ws.cell(r, 2, t).font = Font(size=10)
            r += 1
        ws.freeze_panes = "F4"
        ws.sheet_view.zoomScale = 85

    def source_text(self, src) -> CellRichText:
        if src.kind == "track":
            blocks = [TextBlock(InlineFont(b=True, sz=11), f"{src.camera_id}\nID{src.track_id}"),
                      TextBlock(InlineFont(sz=9), f"\n{src.video_name}" + (f"\n（{self.ax.hm(src.time)}）" if src.time is not None else ""))]
        else:
            head = f"画像\n{src.camera_id} ID{src.track_id}" if src.track is not None else "画像"
            blocks = [TextBlock(InlineFont(b=True, sz=11), head), TextBlock(InlineFont(sz=9), "\n" + Path(src.image_path).name)]
        return CellRichText(blocks)

    def table_borders(self, ws, hr: int, last: int, block_starts: list[int], last_col: int) -> None:
        group_left = {6 + 4 * ti for ti in range(len(self.res.thresholds))}
        group_right = {c + 3 for c in group_left}
        frame = [6 + 4 * ti for ti, th in enumerate(self.res.thresholds) if abs(th - FRAME_TH) < 1e-9]
        for r in range(hr, last + 1):
            for j in range(2, last_col + 1):
                left = _side("thin") if j in ({2, 3} | group_left) else Side()
                right = _side("thin") if j in ({2, 5} | group_right) else Side()
                top = _side("medium", "000000") if (r == hr or r in block_starts) else _side("thin")
                bottom = _side("medium", "000000") if (r == hr or r == last) else _side("thin")
                for c0 in frame:
                    if j == c0:
                        left = _side("thick", RED)
                    if j == c0 + 3:
                        right = _side("thick", RED)
                    if c0 <= j <= c0 + 3:
                        if r == hr:
                            top = _side("thick", RED)
                        if r == last:
                            bottom = _side("thick", RED)
                ws.cell(r, j).border = Border(left=left, right=right, top=top, bottom=bottom)

    def band_chart(self, m: str, si: int, ti: int, bnd: int, same_tracks: list[tuple[int, int, bool]]) -> ScatterChart:
        res = self.res
        col = LIST_COL[m]
        lay = self.layout[(si, ti)]
        blk = res.block(si, ti)
        ls, aux = self.ls, self.aux
        c = _scatter(self.ax, self.y0, self.y1)
        h = self.aux_row[(m, si, ti, bnd)]
        bo = lay["band_others"].get(bnd)
        if bo:
            a, b, _ = bo
            _series(c, Reference(ls, min_col=6, min_row=a, max_row=b), Reference(ls, min_col=_col(col), min_row=a, max_row=b),
                    title="他人の追跡ID", marker=("circle", 3, OTHER, OTHER))
            _series(c, Reference(aux, min_col=5, max_col=6, min_row=h, max_row=h), Reference(aux, min_col=7, max_col=8, min_row=h, max_row=h),
                    title="このカメラの他人の最高類似度", line=(INK2, 0.9, "dash"))
            _series(c, Reference(aux, min_col=5, max_col=6, min_row=h, max_row=h), Reference(aux, min_col=9, max_col=10, min_row=h, max_row=h),
                    title="このカメラの他人すべての平均", line=(INK2, 0.9, "sysDot"))
        src = res.sources[si]
        if src.track is not None and src.time is not None and src.camera_id == self.cams[bnd]:
            _series(c, Reference(aux, min_col=15, max_col=16, min_row=h, max_row=h), Reference(aux, min_col=17, max_col=18, min_row=h, max_row=h),
                    title="検索元の時刻", line=(ACCENT, 1.0, "sysDash"))
        local = {int(t): i for i, t in enumerate(blk.targets)}
        for t, n, is_src in same_tracks:
            i = local.get(t)
            if is_src or i is None:       # 検索元自身（比べない）・この閾値では画像が無い
                continue
            rr = lay["rows"][i]
            sym, _, size = SAME_MARKERS[n % len(SAME_MARKERS)]
            edge = ACCENT if sym in ("x", "star") else "FFFFFF"      # × と ★ は線で描く記号なので、線も赤にする
            _series(c, Reference(ls, min_col=6, min_row=rr), Reference(ls, min_col=_col(col), min_row=rr),
                    title=f"ID{res.tracks[t].track_id}", marker=(sym, size, ACCENT, edge))
        if bo:                  # 他人の最高の点（名前を上に出す）。最後に足して手前に描く
            _series(c, Reference(aux, min_col=11, min_row=h), Reference(aux, min_col=7, min_row=h),
                    title_ref=f"{_q(SHEET_AUX)}!$M${h}", marker=("circle", 7, None, INK), label="t")
        return c

    # ---- サマリ ----
    def build_summary(self) -> None:
        res, k = self.res, self.k
        ws = self.wb.create_sheet(SHEET_SUM, 1)
        n_th = len(res.thresholds)
        meths = list(METHODS)
        ws["A1"] = "同一人物の追跡IDのスコア・他人の最高との差・順位（方法ごと）"
        ws["A1"].font = Font(bold=True, size=14)
        notes = ["順位 = 検索先の他人の追跡IDの中で何位か（同一人物の他の追跡IDは数えない。同点は上位）。差 = スコア − 他人の最高（全カメラ）。"
                 "差が負なら他人に負けている（赤）。順位 1 位は緑",
                 "上位k%平均の列は「条件」シートの k（B3）を書き換えると変わる" if self.formula else
                 f"上位k%平均は k = {_fmt_k(k)}% で計算した値（組の数が多いので Excel 上では k を変えられない）"]
        for i, t in enumerate(notes, 2):
            ws.cell(i, 1, t).font = Font(size=10)
        for j, w in enumerate([24, 30] + [11] * (len(meths) * n_th), 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        rows = []                                   # (検索元の番号, 同一人物の追跡ID or None)
        for si, src in enumerate(res.sources):
            same = sorted(src.same, key=lambda t: (self.band_of[res.tracks[t].camera_id], res.tracks[t].first_time, t))
            rows += [(si, t) for t in same] or [(si, None)]
        r = 5
        for kind, title in (("score", "スコア"), ("diff", "他人の最高との差（スコア − 他人の最高）"), ("rank", "他人の中の順位")):
            ws.cell(r, 1, title).font = Font(bold=True, size=12)
            r += 1
            hr = r
            for j, h in enumerate(["検索元", "同一人物の追跡ID"], 1):
                ws.merge_cells(start_row=hr, start_column=j, end_row=hr + 1, end_column=j)
                ws.cell(hr, j, h)
            for ti, th in enumerate(res.thresholds):
                c0 = 3 + len(meths) * ti
                ws.merge_cells(start_row=hr, start_column=c0, end_row=hr, end_column=c0 + len(meths) - 1)
                ws.cell(hr, c0, f"{th:g}px < 画像")
                for j, m in enumerate(meths):
                    cc = ws.cell(hr + 1, c0 + j, METHODS[m])
                    if m == "topk" and self.formula:
                        cc.value = f'="上位"&{K_NAME}&"%平均"'
                        self.cache(ws, cc.coordinate, f"上位{_fmt_k(k)}%平均")
            for rr in (hr, hr + 1):
                for j in range(1, 3 + len(meths) * n_th):
                    c = ws.cell(rr, j)
                    c.font, c.fill, c.alignment = Font(bold=True, color="FFFFFFFF"), HEAD_FILL, CENTER
            ws.row_dimensions[hr + 1].height = 30
            r = hr + 2
            r_a = r
            for si, t in rows:
                src = res.sources[si]
                ws.cell(r, 1, src.label)
                if t is None:
                    ws.cell(r, 2, "（同一人物の指定なし）")
                else:
                    tr = res.tracks[t]
                    ws.cell(r, 2, f"{tr.camera_id} ID{tr.track_id}（{self.ax.hm(tr.first_time)}）")
                for ti in range(n_th):
                    lay = self.layout[(si, ti)]
                    blk = res.block(si, ti)
                    local = {int(x): i for i, x in enumerate(blk.targets)}
                    for j, m in enumerate(meths):
                        cell = ws.cell(r, 3 + len(meths) * ti + j)
                        i = local.get(t) if t is not None else None
                        if i is None:
                            cell.value = "—"
                            cell.alignment = CENTER
                            continue
                        v = lay["vals"][m]
                        own = float(v[i])
                        oth = np.array([v[x] for x in lay["others_idx"]])
                        row_ref = f"{_q(SHEET_LIST)}!{LIST_COL[m]}{lay['rows'][i]}"
                        if lay["others"]:
                            a, b = lay["others"]
                            rng = f"{_q(SHEET_LIST)}!${LIST_COL[m]}${a}:${LIST_COL[m]}${b}"
                        if kind == "score":
                            val, f = own, f"={row_ref}"
                            cell.number_format = "0.000"
                        elif not lay["others"]:
                            cell.value = "—"
                            cell.alignment = CENTER
                            continue
                        elif kind == "diff":
                            val, f = own - float(oth.max()), f"={row_ref}-MAX({rng})"
                            cell.number_format = "+0.000;-0.000;0.000"
                        else:
                            val, f = rank_among_others(own, oth), f"=1+SUMPRODUCT(--({rng}>{row_ref}))"
                            cell.number_format = "0"
                        if m == "topk" and self.formula:
                            cell.value = f
                            self.cache(ws, cell.coordinate, val)
                        else:
                            cell.value = val
                r += 1
            rng_all = f"C{r_a}:{get_column_letter(2 + len(meths) * n_th)}{r - 1}"
            top = f"C{r_a}"         # 数式は範囲の左上のセルを基準にした相対参照。「—」（文字）は Excel では数より大きいとみなされるので数だけに当てる
            if kind == "diff":
                ws.conditional_formatting.add(rng_all, FormulaRule(formula=[f"AND(ISNUMBER({top}),{top}<0)"], fill=BAD_FILL))
            elif kind == "rank":
                ws.conditional_formatting.add(rng_all, FormulaRule(formula=[f"AND(ISNUMBER({top}),{top}=1)"], fill=GOOD_FILL))
                ws.conditional_formatting.add(rng_all, FormulaRule(formula=[f"AND(ISNUMBER({top}),{top}>1)"], fill=BAD_FILL))
            r += 2
        ws.freeze_panes = "C1"

    # ---- 条件 ----
    def build_conditions(self) -> None:
        res, k = self.res, self.k
        ws = self.wb.active
        ws.title = SHEET_COND
        ws.column_dimensions["A"].width = 30
        ws.column_dimensions["B"].width = 120
        ws["A1"] = "類似スコアレポート"
        ws["A1"].font = Font(bold=True, size=14)
        ws["A3"] = "上位k%平均の k（%）"
        ws["B3"] = float(k)
        ws["B3"].fill, ws["B3"].font, ws["B3"].alignment = K_FILL, Font(bold=True, size=12), Alignment(horizontal="left")
        ws["B3"].border = Border(*(_side("medium", "000000"),) * 4)
        if self.formula:
            note = ("↑ この数（0 より大きく 100 以下）を書き換えると、「上位k%平均」の一覧・サマリ・分布図が変わる"
                    "（保護ビューのときは「編集を有効にする」を押してから）")
            dv = DataValidation(type="decimal", operator="between", formula1="0.000001", formula2="100", showErrorMessage=True,
                                errorTitle="k の値", error="0 より大きく 100 以下の数を入れてください")
            ws.add_data_validation(dv)
            dv.add("B3")
        else:
            note = (f"↑ 組の数（{res.total_pairs():,}）が「類似度データ」に置ける数（約 105 万 × {MAX_DATA_COLS} 列）を超えるので、"
                    "上位k%平均は出力時の k で計算した値（Excel 上では変えられない）。k を変えるときは、アプリの類似スコアレポート出力で k を指定して出力し直す")
        ws["B4"] = note
        ws["B4"].font = Font(size=10, color=f"FF{INK2}")
        ths = " / ".join(f"{th:g}px 超: 画像 {res.counts.get(f'{th:g}', {}).get('images', 0):,} 枚・追跡ID {res.counts.get(f'{th:g}', {}).get('tracks', 0):,}"
                         for th in res.thresholds)
        srcs = "\n".join(f"{i + 1}. {s.label}" + (f"（{s.image_path}）" if s.kind == "image" else "") for i, s in enumerate(res.sources))
        info = [("代表ベクトルのマージ単位（秒）", f"{res.merge_sec:g}"),
                ("比較対象フォルダ", res.gallery_dir),
                ("算出結果ファイル", self.result_path or "—"),
                ("算出日時", res.created),
                ("出力日時", datetime.now().strftime("%Y/%m/%d %H:%M:%S")),
                ("特徴量モデル", res.feature_model),
                ("ランドマークモデル", res.landmark_model),
                ("顔の採用基準", res.adopt_text),
                ("比較対象の画像数・追跡ID数", ths),
                ("検索元", srcs)]
        if any(s.kind == "image" for s in res.sources):
            info.append(("同一人物の追跡ID（検索元が画像）", (res.same_text or "（指定なし）")
                         + "。検索元の画像が比較対象の画像と同じなら、その画像の追跡IDは検索先に入れない"))
        else:
            info.append(("同一人物の追跡ID情報", res.groups_text or "（指定なし）"))
        if res.missing:
            info.append(("比較対象に無い追跡ID", "、".join(res.missing) + "（採用できる画像が無いので、同一人物・検索元に入れていない）"))
        r = 6
        for a, b in info:
            ws.cell(r, 1, a).font = Font(bold=True)
            c = ws.cell(r, 2, b)
            c.alignment = TOP_LEFT
            r += 1
        r += 1
        ws.cell(r, 1, "スコアの出し方").font = Font(bold=True, size=12)
        r += 1
        for m in METHODS:
            ws.cell(r, 1, METHODS[m]).font = Font(bold=True)
            ws.cell(r, 2, METHOD_NOTE[m]).alignment = TOP_LEFT
            r += 1
        r += 1
        ws.cell(r, 1, "見方・注意").font = Font(bold=True, size=12)
        r += 1
        for t in ["分布図のシート（平均値・中央値・上位k%平均・代表ベクトル）: 行 = 検索元 × 検索先が映ったカメラ、列 = 顔の高さの閾値（40px の列を赤枠で囲む）。"
                  "点 = 検索先の追跡ID 1 つ（赤 = 同一人物として指定した追跡ID、灰 = 他人）",
                  "検索元が追跡IDのときは、同一人物の追跡ID情報のうち検索元を含む行の追跡IDを同一人物にする。検索元の追跡ID自身は検索先に入れない",
                  "「一覧」は分布図のデータ（グラフが行の位置を参照している）なので、並べ替えないこと（並べ替えるときは別のシートにコピーしてから）",
                  "「類似度データ」は上位k%平均の計算に使う累積和（検索元 × 検索先の追跡IDごとに、組の類似度を高い順に足したもの）。"
                  "1 列に約 105 万までなので、多いときは列を分ける（どの列の何行目からかは「一覧」の右端の 2 列）"]:
            ws.cell(r, 2, t).alignment = TOP_LEFT
            r += 1
        self.wb.defined_names[K_NAME] = DefinedName(K_NAME, attr_text=f"{_q(SHEET_COND)}!{K_CELL}")

    def build(self, path: Path) -> None:
        self.build_conditions()
        self.build_list()
        self.build_aux()
        for m in CHART_METHODS:
            self.method_sheet(m)
        self.build_summary()
        if self.formula:
            ds = self.wb.create_sheet(SHEET_DATA)
            ds["A1"] = "累積和"
        # シートの並び: 条件 / サマリ / 分布図 4 枚 / 一覧 / 図の補助 / 類似度データ
        order = [SHEET_COND, SHEET_SUM] + [SHEET_OF[m] for m in CHART_METHODS] + [SHEET_LIST, SHEET_AUX] + ([SHEET_DATA] if self.formula else [])
        self.wb._sheets = [self.wb[n] for n in order]
        self.wb.active = 2
        for ws in self.wb.worksheets:
            ws.sheet_view.tabSelected = ws.title == SHEET_OF[CHART_METHODS[0]]
        self.wb.calculation.fullCalcOnLoad = True
        path.parent.mkdir(parents=True, exist_ok=True)
        self.wb.save(path)
        cols = [np.concatenate(c) if c else np.zeros(0) for c in self.data_cols]
        _postprocess(path, self.cached, cols if self.formula else None)


def _col(letter: str) -> int:
    from openpyxl.utils import column_index_from_string
    return column_index_from_string(letter)


# ---- 保存後の XML の書き換え ----


def _sheet_paths(z: zipfile.ZipFile) -> dict[str, str]:
    """シート名 → zip 内の XML のパス。"""
    wb = z.read("xl/workbook.xml").decode("utf-8")
    rels = z.read("xl/_rels/workbook.xml.rels").decode("utf-8")
    target = {m.group(1): m.group(2) for m in re.finditer(r'<Relationship[^>]*Id="([^"]+)"[^>]*Target="([^"]+)"', rels)}
    target.update({m.group(2): m.group(1) for m in re.finditer(r'<Relationship[^>]*Target="([^"]+)"[^>]*Id="([^"]+)"', rels)})
    out = {}
    for m in re.finditer(r'<sheet [^>]*name="([^"]+)"[^>]*r:id="([^"]+)"', wb):
        name = m.group(1).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&apos;", "'")
        t = target[m.group(2)].lstrip("/")
        out[name] = t if t.startswith("xl/") else "xl/" + t
    return out


def _fill_cached(xml: str, values: dict[str, object]) -> str:
    """数式セル（<c r="X" ...><f>…</f><v/></c>）に計算済みの値を入れる。"""
    def rep(m):
        ref, attrs, f = m.group(1), m.group(2), m.group(3)
        if ref not in values:
            return m.group(0)
        v = values[ref]
        if isinstance(v, str):
            return f'<c r="{ref}"{attrs} t="str"><f>{f}</f><v>{escape(v)}</v></c>'
        return f'<c r="{ref}"{attrs}><f>{f}</f><v>{float(v)!r}</v></c>'
    # 数式は XML でエスケープ済み（"<" を含まない）なので [^<]* で 1 つのセルの中だけを見る（ほかのセルにまたがって一致させない）
    return re.sub(r'<c r="([A-Z]+\d+)"([^>]*)><f>([^<]*)</f>(?:<v\s*/>|<v></v>)</c>', rep, xml)


def _data_sheet_chunks(cols: list[np.ndarray], step: int = 50_000):
    """類似度データのシートの XML を少しずつ返す（列ごとに累積和を 2 行目から縦に並べる。1 行目は見出し）。
    値は有効数字 7 桁（上位k%平均の誤差は 1e-6 以下）。全体を文字列にしてから書くと数百 MB になるので、step 行ずつ作って書く。"""
    n_rows = max((len(c) for c in cols), default=0)
    last = get_column_letter(max(1, len(cols)))
    letters = [get_column_letter(j) for j in range(1, len(cols) + 1)]
    head = "".join(f'<c r="{c}1" t="inlineStr"><is><t>累積和{j + 1 if len(cols) > 1 else ""}</t></is></c>' for j, c in enumerate(letters))
    yield ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
           f'<dimension ref="A1:{last}{n_rows + 1}"/>'
           '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
           f'</sheetView></sheetViews><sheetFormatPr defaultRowHeight="15"/><cols><col min="1" max="{len(cols) or 1}" width="14" customWidth="1"/></cols>'
           f'<sheetData><row r="1">{head}</row>').encode("utf-8")
    for s in range(0, n_rows, step):
        e = min(n_rows, s + step)
        texts = [[f"{v:.7g}" for v in c[s:e].tolist()] for c in cols]
        rows = []
        for i in range(e - s):
            r = s + i + 2
            rows.append(f'<row r="{r}">' + "".join(f'<c r="{letters[j]}{r}"><v>{t[i]}</v></c>' for j, t in enumerate(texts) if i < len(t))
                        + "</row>")
        yield "".join(rows).encode("utf-8")
    yield b'</sheetData><pageMargins left="0.75" right="0.75" top="1" bottom="1" header="0.5" footer="0.5"/></worksheet>'


def _no_auto_title(xml: str) -> str:
    """グラフに自動タイトルを出させない（系列が 1 つのグラフに Excel が系列名をタイトルとして描くのを防ぐ）。"""
    if "autoTitleDeleted" in xml:
        return xml
    return xml.replace("<chart>", '<chart><autoTitleDeleted val="1" />', 1)


def _postprocess(path: Path, cached: dict[str, dict[str, object]], data: list[np.ndarray] | None) -> None:
    fd, name = tempfile.mkstemp(suffix=".xlsx", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        with zipfile.ZipFile(path) as z, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            paths = _sheet_paths(z)
            sheet_of = {p: s for s, p in paths.items()}
            for item in z.infolist():
                fn = item.filename
                if data is not None and sheet_of.get(fn) == SHEET_DATA:
                    with out.open(item, "w", force_zip64=True) as f:
                        for chunk in _data_sheet_chunks(data):
                            f.write(chunk)
                    continue
                body = z.read(fn)
                if sheet_of.get(fn) in cached:
                    body = _fill_cached(body.decode("utf-8"), cached[sheet_of[fn]]).encode("utf-8")
                elif fn.startswith("xl/charts/chart") and fn.endswith(".xml"):
                    body = _no_auto_title(body.decode("utf-8")).encode("utf-8")
                out.writestr(item, body)
        os.replace(tmp, path)       # 置き換えは一度に（途中で失敗しても元の xlsx か新しい xlsx のどちらか）
    finally:
        tmp.unlink(missing_ok=True)


def report_filename(now: datetime | None = None) -> str:
    now = now or datetime.now()
    return f"類似スコアレポート_{now:%Y%m%d}_{now:%H%M%S}.xlsx"


def k_adjustable(res: ScoreResult, rows_per_col: int = MAX_DATA_ROWS) -> bool:
    """Excel 上で k を変えられる（類似度データに組の累積和が収まる）か。検索先 1 つぶんは列をまたがないので、
    列ごとに最大で「一番大きい検索先の組数 − 1」だけ余ることを見込む。"""
    big = max((int(np.max(np.diff(b.offsets))) for b in res.blocks.values() if len(b.offsets) > 1), default=0)
    return res.total_pairs() <= MAX_DATA_COLS * (rows_per_col - max(big - 1, 0))


def write_score_report(path: Path | str, res: ScoreResult, topk_pct: float | None = None, result_path: str = "",
                       formula: bool | None = None, rows_per_col: int = MAX_DATA_ROWS) -> dict:
    """算出結果 res を Excel に書く。topk_pct = 上位k%平均の k（None なら算出時の k）。
    formula = None なら、組の累積和が類似度データ（1 列 約 105 万 × 最大 MAX_DATA_COLS 列）に収まるときだけ、
    k を Excel 上で変えられる数式にする。rows_per_col = 類似度データの 1 列に置く数（テスト用）。
    戻り値: {"formula": 数式にしたか, "charts": 分布図の数, "list_rows": 一覧の行数, "data_values": 類似度データの数, "data_cols": 列の数}"""
    path = Path(path)
    k = float(res.topk_pct if topk_pct is None else topk_pct)
    if not 0 < k <= 100:
        raise ValueError("上位k%平均の k は 0 より大きく 100 以下にしてください")
    if formula is None:
        formula = k_adjustable(res, rows_per_col)
    elif formula and not k_adjustable(res, rows_per_col):
        raise ValueError(f"組の数 {res.total_pairs():,} が多すぎて、Excel 上で k を変えられる形にできません")
    w = _Writer(res, k, result_path, formula)
    w.rows_per_col = rows_per_col
    w.build(path)
    n_charts = sum(1 for si in range(len(res.sources)) for ti in range(len(res.thresholds)) if res.block(si, ti).n_src) * len(w.cams) * len(CHART_METHODS)
    return {"formula": formula, "charts": n_charts, "list_rows": w.n_list_rows, "data_values": w.n_data,
            "data_cols": len(w.data_cols) if formula else 0}
