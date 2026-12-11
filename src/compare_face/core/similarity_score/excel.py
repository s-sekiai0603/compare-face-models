r"""類似スコアレポート（Excel・追跡ID単位）の書き出し。

見るシート: サマリ / 最大値 / 平均値 / 中央値 / 上位50%平均 / 上位75%平均 / 上位90%平均 / 代表ベクトル（分布図。方法ごとに 1 シート。
上位k%平均のシート名は出力時の k）/ 一覧。図の補助・類似度データは隠しシート（グラフと上位k%平均の数式が参照するので
消さない。Excel の「再表示」で見られる）。フォントはすべて Meiryo UI（既定のフォント・セル・リッチテキスト・グラフの文字）。
- 分布図のシートの図の右: 類似確率レポートの「確率 上位」とカメラごとの統計の表と同じもの（そのシートのスコアの高い順。
  カメラごと 10 件、検索元ごとの下の「全カメラ」の段に 50 件。顔画像は 1 件 1 枚）。最小値（N×M 組の最小）は一覧に出す。
- 登場時刻は秒未満を切り捨てて置く（類似確率の一覧と同じ表示。Excel の h:mm:ss は四捨五入で表示するので）。
- サマリ: 上に k（上位k%平均の k を書き換えるセル B3〜B5 = 名前 TOPK_PCT1〜3）と条件、その下に同一人物の追跡IDの表
  （同一人物の追跡ID = カメラ・追跡ID・出現時間（秒まで）。方法ごとに スコア・他人の最高との差・順位）、検索元の顔画像
  （類似確率レポートの「比較元の顔画像」と同じく最大 10 枚）、最後にスコアの出し方と見方。
- 分布図のシート（方法ごと）: 行 = 検索元 × 検索先が映ったカメラ（カメラIDの大きい順。段ごとに地の色を変える）、列 = 顔の高さ
  （40px 以上の 1 列。以前の算出結果は 20 / 40 / 60px 超の 3 列で、40px の列を赤枠で囲む）。
  図は Excel のグラフ（散布図）で、点は「一覧」、線・他人の最高の点は「図の補助」を参照する。
- 上位k%平均は、k のセル（名前 TOPK_PCT1〜3）を参照する数式で出す。組の類似度を高い順に足した累積和を「類似度データ」
  に置き、k% の組の数の位置の累積和 ÷ 組の数で求める（scores.topk_count と同じ切り上げ）。k を書き換えると一覧・サマリ・図が変わる
  （シート名は Excel の数式で変えられないので出力時の k のまま。表題は変わる）。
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

from copy import copy

import numpy as np
from openpyxl import Workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont as _InlineFont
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
from openpyxl.drawing.text import Font as _TypeFace
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, PatternFill, Side
from openpyxl.styles import Font as _XLFont
from openpyxl.utils import get_column_letter
from openpyxl.utils.indexed_list import IndexedList
from openpyxl.utils.units import pixels_to_EMU
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation

from .result import ScoreResult
from .scores import CHART_METHODS, METHODS, TOPK_METHODS, check_topk_pcts, method_label, rank_among_others, topk_index

MAX_DATA_ROWS = 1_048_576 - 1           # 類似度データの 1 列に置ける数（1 行目は見出し）
MAX_DATA_COLS = 4                       # 類似度データの列の数の上限（約 420 万。これを超えるとファイル・メモリが大きすぎるので k は固定にする）
FRAME_TH = 40.0                         # 赤枠で囲む閾値の列
SHEET_SUM, SHEET_LIST, SHEET_AUX, SHEET_DATA = "サマリ", "一覧", "図の補助", "類似度データ"
SHEET_OF = {"max": "最大値", "mean": "平均値", "median": "中央値", "rep": "代表ベクトル"}     # 分布図のシート（上位k%平均は「上位50%平均」など k の値）
K_CELLS = {m: f"$B${3 + i}" for i, m in enumerate(TOPK_METHODS)}      # サマリシートの k のセル（B3・B4・B5）
K_NAMES = {m: f"TOPK_PCT{i + 1}" for i, m in enumerate(TOPK_METHODS)}  # その名前
LEFT_HEADS = ["カメラ", "追跡ID", "出現時間"]                           # サマリの表の「同一人物の追跡ID」の列（A〜C）
G0 = 1 + len(LEFT_HEADS)                # サマリの表の方法（閾値）ごとの列の始まり（D 列）。検索元は条件の行に書く
SUM_LEFT_WIDTHS = [24, 9, 10]           # サマリの A〜C 列の幅（A は条件の行の見出しも兼ねる）
FACE_MAX, FACE_PX = 10, 100             # サマリに貼る検索元の顔画像の枚数・高さ px（類似確率レポートの「比較元の顔画像」と同じ）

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
PT = 12700                              # 1pt（EMU）
BAND_PT = 96                            # 分布図の段の行の高さ（pt）
DIST_LAYOUT = (0.085, 0.07, 0.895, 0.72)   # グラフの内側の枠（左, 上, 幅, 高さ。グラフ全体に対する割合）
EXCEL_EPOCH = datetime(1899, 12, 30)
LIST_HEADS = ["検索元", "閾値", "カメラID", "動画", "追跡ID", "登場時刻", "同一人物", "検索元の画像数", "検索先の画像数", "組数",
              "最大値", "最小値", "平均値", "中央値", "上位k1%平均", "上位k2%平均", "上位k3%平均", "代表ベクトル", "代表ベクトルの組数",
              "類似度データの行", "類似度データの列"]
LIST_COL = {"max": "K", "min": "L", "mean": "M", "median": "N", "topk1": "O", "topk2": "P", "topk3": "Q", "rep": "R"}
DATA_ROW_COL, DATA_COL_COL = "T", "U"   # 一覧の「類似度データの行・列」（上位k%平均の数式が参照する）
METHOD_NOTE = {
    "max": "検索元の画像 N 枚 × 検索先の追跡IDの画像 M 枚の N×M 組の類似度の最大（以前の分布図と同じ値）",
    "mean": "N×M 組の類似度の平均",
    "median": "N×M 組の類似度の中央値",
    "topk": "N×M 組を類似度の高い順に並べ、上位 k% の組（組数 × k ÷ 100 を切り上げ、最低 1 組）の平均。k = 100 なら平均値、k が小さいほど最大値に近づく",
    "rep": "検索元・検索先それぞれの画像を時刻順に「マージ単位」秒ずつまとめ（先頭の画像から数え、区間を過ぎた次の画像から次のまとまり。"
           "外見識別（D:\\tools\\verify_appearnce_reid）の特徴量マージと同じ）、特徴量を平均して L2 正規化した代表ベクトルどうしの類似度の最大",
}


FONT_NAME = "Meiryo UI"                 # レポートのフォント（セル・リッチテキスト・グラフの文字すべて）


def Font(**kw) -> _XLFont:             # noqa: N802  openpyxl の Font と同じ使い方で、フォント名だけ Meiryo UI にする
    return _XLFont(name=FONT_NAME, **kw)


def InlineFont(**kw) -> _InlineFont:   # noqa: N802  リッチテキストの文字も Meiryo UI
    return _InlineFont(rFont=FONT_NAME, **kw)


def _new_workbook() -> Workbook:
    """既定のフォント（書式を指定していないセル・標準スタイル）を Meiryo UI 11pt にしたブック。
    行の多いシートを XML で直接書くセルも既定のフォントになる。"""
    wb = Workbook()
    base = _XLFont(name=FONT_NAME, sz=11, family=3, charset=128)
    wb._fonts = IndexedList([base])
    wb._named_styles[0].font = copy(base)            # 標準（Normal）
    return wb


def list_sheet_name(res) -> str:
    """一覧のシート名 = 検索元（カメラ_動画（拡張子なし）_追跡ID。画像は 画像_<ファイル名>）。検索元が複数なら「一覧」。
    Excel のシート名に使えない文字は _ にし、31 文字までにする。"""
    if len(res.sources) != 1:
        return SHEET_LIST
    s = res.sources[0]
    name = f"{s.camera_id}_{s.video_name}_{s.track_id}" if s.kind == "track" else f"画像_{Path(s.image_path).stem}"
    return re.sub(r"[\\/*?:\[\]']", "_", name)[:31] or SHEET_LIST


def _note(m: str) -> str:
    return METHOD_NOTE["topk" if topk_index(m) is not None else m]


def _tid(track_id: str):
    """追跡IDは数ならセルに数で入れる（"007" のような 0 始まりは文字のまま）。"""
    return int(track_id) if track_id.isdigit() and str(int(track_id)) == track_id else track_id


# ---- 書式の部品 ----
def _side(style=None, color=GRAY_LINE) -> Side:
    return Side(style=style, color=f"FF{color}") if style else Side()


def _ln(color=None, pt=1.0, dash=None, cap=None) -> LineProperties:
    if color is None:
        return LineProperties(noFill=True)
    return LineProperties(solidFill=color, w=round(pt * PT), prstDash=dash, cap=cap)


def _text_props(size, color=INK, bold=False) -> RichText:
    cp = CharacterProperties(sz=round(size * 100), solidFill=color, b=bold, latin=_TypeFace(typeface=FONT_NAME),
                             ea=_TypeFace(typeface=FONT_NAME))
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
        self.time_fmt = "h:mm:ss" if self.absolute else "[h]:mm:ss"     # 時刻だけ（秒まで）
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

    def hms(self, sec: float) -> str:
        """時刻（秒まで。時の 0 埋めなし）。"""
        if self.absolute:
            d = datetime.fromtimestamp(sec)
            return f"{d.hour}:{d.minute:02d}:{d.second:02d}"
        s = int(sec)
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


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


def _th_word(res: ScoreResult) -> str:
    """「その高さ〇〇画像」の〇〇（版 2 = 以上の / 版 1 = を超える）。"""
    return "以上の" if res.height_ge else "を超える"


def _scope_note(res: ScoreResult) -> str:
    """分布図の注記の「総追跡ID数」に足す条件（縦横比率を使った・検索先を Excel の人物に絞ったとき。どちらも無ければ空）。"""
    parts = ([f"顔の縦横比率 {res.min_aspect:g} 未満の画像は使わない"] if res.min_aspect is not None else []) + \
            (["検索先は Excel の人物の追跡IDだけ（サマリの「検索先」）"] if res.target_text else [])
    return "。" + "。".join(parts) if parts else ""


def _th_title(res: ScoreResult) -> str:
    """表題の閾値の書き方（1 通りなら「顔の高さ 40px 以上」、複数なら「顔画像のサイズ閾値ごと」）。"""
    return f"顔の高さ {res.th_text(res.thresholds[0])}" if len(res.thresholds) == 1 else "顔画像のサイズ閾値ごと"


def _group_widths(n_groups: int) -> list[float]:
    """分布図の列のまとまり（1 つ = 4 列）の幅。まとまりが 1 つ（画像ペア単位）なら図を横に広げる。"""
    return [13, 13, 13, 21] if n_groups > 1 else [24, 24, 24, 38]


def _topk_n(r: int, name: str) -> str:
    """一覧の行 r の上位 k% の組の数（scores.topk_count と同じ）。name = k のセルの名前（TOPK_PCT1〜3）。"""
    return f"MIN($J{r},MAX(1,ROUNDUP(ROUND($J{r}*{name}/100,9),0)))"


# ---- 本体 ----
class _Writer:
    def __init__(self, res: ScoreResult, ks, result_path: str, formula: bool):
        self.res, self.ks, self.result_path, self.formula = res, check_topk_pcts(ks), result_path, formula
        self.list_name = list_sheet_name(res)
        self.cams = res.camera_order()
        self.band_of = {c: i for i, c in enumerate(self.cams)}
        self.cached: dict[str, dict[str, object]] = {}
        secs = [s.time for s in res.sources if s.time is not None]
        for si, ti in res.blocks:
            secs += res.target_times(si, ti).tolist()
        self.ax = _TimeAxis(secs)
        lows = [-0.25]
        for b in res.blocks.values():
            if len(b.targets):
                lows += [float(np.min(b.values(m, self.ks))) for m in CHART_METHODS]
        self.y0, self.y1 = min(-0.25, math.floor(min(lows) * 4) / 4), 1.0
        self.wb = _new_workbook()
        self.rows_per_col = MAX_DATA_ROWS
        self.data_cols: list[list[np.ndarray]] = [[]]      # 類似度データの列ごとの累積和（検索先 1 つぶんを列をまたがずに置く）

    def cache(self, ws, coord: str, value) -> None:
        self.cached.setdefault(ws.title, {})[coord] = value

    def band(self, ti_track: int) -> int:
        return self.band_of[self.res.tracks[ti_track].camera_id]

    def label(self, m: str) -> str:
        return method_label(m, self.ks)

    def sheet_name(self, m: str) -> str:
        """分布図のシート名（上位k%平均は出力時の k の値: 「上位50%平均」）。"""
        return SHEET_OF.get(m) or self.label(m)

    def label_formula(self, m: str, suffix: str = "") -> str:
        """上位k%平均の見出しの数式（k のセルを書き換えると変わる）。"""
        return f'="上位"&{K_NAMES[m]}&"%平均{suffix}"'

    def time_note(self) -> str:
        """登場時刻（出現時間）の決め方（版 3 = 類似確率と同じ。版 2 以前は採用画像の最早）。"""
        return ("その追跡IDの画像の最早の時刻。採用基準・顔の高さに外れる画像も含む（類似確率と同じ）" if self.res.version >= 3
                else "その追跡IDの採用画像の最早の時刻（以前の版の算出結果）")

    # ---- 一覧（図のデータ） ----
    def build_list(self) -> None:
        res, ks = self.res, self.ks
        ws = self.wb.create_sheet(self.list_name)
        self.ls = ws
        widths = [26, 8, 9, 18, 8, 19, 8, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 10, 12, 10]
        for j, (h, w) in enumerate(zip(LIST_HEADS, widths), 1):
            c = ws.cell(1, j, h)
            c.font, c.fill, c.alignment = Font(bold=True, color="FFFFFFFF"), HEAD_FILL, CENTER
            ws.column_dimensions[get_column_letter(j)].width = w
        for m in TOPK_METHODS:
            coord = f"{LIST_COL[m]}1"
            if self.formula:
                ws[coord] = self.label_formula(m)
                self.cache(ws, coord, self.label(m))
            else:
                ws[coord] = self.label(m)
        ws.row_dimensions[1].height = 30
        ws.freeze_panes = "A2"
        r, data_row = 2, 2
        self.layout: dict[tuple[int, int], dict] = {}
        for si, src in enumerate(res.sources):
            same = res.same_set(si)
            for ti, th in enumerate(res.thresholds):
                blk = res.block(si, ti)
                vals = {m: blk.values(m, ks) for m in LIST_COL}          # 方法 + 最小値
                times = res.target_times(si, ti)
                cs = blk.cumsums() if self.formula else None
                idx = range(len(blk.targets))
                others = sorted((i for i in idx if int(blk.targets[i]) not in same), key=lambda i: (self.band(blk.targets[i]), times[i], i))
                sames = sorted((i for i in idx if int(blk.targets[i]) in same), key=lambda i: (self.band(blk.targets[i]), times[i], i))
                lay = {"rows": {}, "band_others": {}, "others": None, "vals": vals, "times": times}
                r_first = r
                for i in others + sames:
                    t = res.tracks[int(blk.targets[i])]
                    n_pairs = int(blk.offsets[i + 1] - blk.offsets[i])
                    tid = _tid(t.track_id)
                    if self.formula and data_row + n_pairs - 1 > self.rows_per_col + 1:     # この列に入りきらなければ次の列
                        self.data_cols.append([])
                        data_row = 2
                    data_col = get_column_letter(len(self.data_cols))
                    row = [src.label, res.th_text(th), t.camera_id, t.video_name, tid, self.ax.x(math.floor(times[i])),
                           "○" if int(blk.targets[i]) in same else "", blk.n_src, int(blk.n_tgt[i]), n_pairs]
                    row += [float(vals[m][i]) for m in LIST_COL]          # 最大値・最小値・平均値・中央値・上位k%平均 3 つ・代表ベクトル
                    row += [int(blk.n_src_rep) * int(blk.n_tgt_rep[i]),
                            data_row if self.formula else None, data_col if self.formula else None]
                    for j, v in enumerate(row, 1):
                        if v is not None:
                            ws.cell(r, j, v)
                    ws.cell(r, 6).number_format = self.ax.cell_fmt
                    for col in LIST_COL.values():
                        ws[f"{col}{r}"].number_format = "0.0000"
                    if self.formula:
                        for m in TOPK_METHODS:
                            n = _topk_n(r, K_NAMES[m])
                            coord = f"{LIST_COL[m]}{r}"
                            ws[coord] = f"=INDEX({_q(SHEET_DATA)}!${data_col}:${data_col},${DATA_ROW_COL}{r}+{n}-1)/{n}"
                            self.cache(ws, coord, float(vals[m][i]))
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
                        for j, val in enumerate([self.label(m), src.label, res.th_text(th), cam, self.ax.lo, self.ax.hi], 1):
                            ws.cell(h, j, val)
                        bo = lay["band_others"].get(bnd)
                        if bo:
                            a, b, ids = bo
                            arr = np.array([v[i] for i in ids])
                            imax = int(np.argmax(arr))
                            mx, mean = float(arr[imax]), float(arr.mean())
                            t_mx = float(math.floor(lay["times"][ids[imax]]))     # 一覧の登場時刻と同じく秒未満は切り捨て
                            tid = res.tracks[int(blk.targets[ids[imax]])].track_id
                            label = f"他人の最高 ID{tid} {self.ax.hm(t_mx)}"
                            ws.cell(h, 14, len(ids))
                            if self.formula and m in TOPK_METHODS:
                                rng = f"{_q(self.list_name)}!${col}${a}:${col}${b}"
                                cells = {"G": f"=MAX({rng})", "H": f"=G{h}", "I": f"=AVERAGE({rng})", "J": f"=I{h}",
                                         "K": f"=INDEX({_q(self.list_name)}!$F${a}:$F${b},MATCH(G{h},{rng},0))",
                                         "L": f'="ID"&INDEX({_q(self.list_name)}!$E${a}:$E${b},MATCH(G{h},{rng},0))',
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

    def method_sheet(self, m: str, tmp: Path) -> None:
        """方法 m の分布図のシート（列 = 顔の高さの閾値。既定は 40px 以上の 1 列）。図の右にそのカメラの統計と上位、
        検索元ごとの下に全カメラの上位（類似確率レポートの「確率 上位」と同じ件数。並びはこのシートのスコアの高い順）。"""
        res = self.res
        multi = len(res.thresholds) > 1
        groups = [{"head": f"{res.th_text(th)}の画像（総追跡ID数：{res.counts.get(f'{th:g}', {}).get('tracks', 0):,}）", "ti": ti,
                   "frame": multi and abs(th - FRAME_TH) < 1e-9,
                   "chart": lambda si, bnd, same, ti=ti: self.band_chart(m, si, ti, bnd, same)} for ti, th in enumerate(res.thresholds)]
        sub = _th_title(res)
        title = f"類似スコアの分布図（{self.label(m)}・{sub}）"
        ws, r = self.dist_sheet(self.sheet_name(m), title, self.legend_items(), groups, side=self.side_spec(m, tmp))
        ki = topk_index(m)
        if ki is not None and self.formula:
            ws["B1"] = f'="類似スコアの分布図（上位"&{K_NAMES[m]}&"%平均・{sub}）"'
            self.cache(ws, "B1", title)
        w = _th_word(res)
        k = _fmt_k(self.ks[ki]) if ki is not None else ""
        k_note = (f"。k はサマリの B{3 + ki}（今は {k}%。書き換えると図と表題も変わる。シート名は出力時の k のまま）" if self.formula
                  else f"。k = {k}% で計算した値") if ki is not None else ""
        notes = [f"スコア（{self.label(m)}）: {_note(m)}{k_note}",
                 ("列 = 顔の高さの閾値（40px の列を赤枠で囲む）。" if multi else "")
                 + f"顔の高さ: その高さ{w}画像だけを、検索元・同一人物・他人のすべてで使う。総追跡ID数 = その高さ{w}画像のある追跡ID"
                 f"（検索元・同一人物を含む{_scope_note(res)}）。1 点 = 検索先の追跡ID 1 つ。横 = 追跡IDの登場時刻（{self.time_note()}）、縦 = スコア",
                 "段 = 検索先が映ったカメラ。○ = そのカメラの他人の追跡IDの中でスコアが一番高いもの、破線 = そのスコア、点線 = そのカメラの他人すべての平均。"
                 "赤の縦の点線 = 検索元の追跡IDの時刻（自分とは比べないので点は無い）",
                 f"図の右 = そのカメラの統計（{self.label(m)}）と、{self.label(m)}の高い順の上位（同点は登場の早い順。顔画像はその追跡IDの"
                 f"{res.th_text(res.thresholds[self.face_ti()])}の画像の真ん中の時刻の 1 枚）。各検索元の下の「全カメラ」の段 = 全カメラの上位。"
                 "件数は類似確率レポートの「確率 上位」と同じ（カメラごと 10 件・全カメラ 50 件）"
                 + ("。上位の並びと値は出力時の k（k を書き換えても変わらない）" if ki is not None and self.formula else "")]
        if m == "rep":
            notes.append(f"代表ベクトルのマージ単位: {res.merge_sec:g} 秒")
        for t in notes:
            ws.cell(r, 2, t).font = Font(size=10)
            r += 1

    def dist_sheet(self, name: str, title: str, legend, groups: list[dict], side: dict | None = None):
        """分布図のシート（行 = 検索元 × 検索先が映ったカメラ、列 = groups）。追跡ID単位・画像ペア単位で共用する。
        groups = [{"head": 見出し, "formula": 見出しの数式 or None, "ti": 閾値の番号, "frame": 赤枠か, "chart": fn(si, 段, 段の同一人物)}]。
        side = 図の右の列（追跡ID単位の分布図だけ）: {"widths", "head": [1 列目, 2 列目から], "band": fn(ws, 行, 列, si, 段),
        "n_extra": 検索元ごとの下に足す段の数, "extra_label", "extra": fn(ws, 行, 列, si, 何段目)}。
        戻り値: (シート, 注記を書き始める行)。"""
        res = self.res
        ws = self.wb.create_sheet(name)
        n_g = len(groups)
        last_col = 5 + 4 * n_g
        side_col = last_col + 1
        for j, w in enumerate([3.125, 15.125, 9, 8, 13] + _group_widths(n_g) * n_g + (side["widths"] if side else []), 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ws["B1"] = title
        ws["B1"].font = Font(bold=True, size=14)
        ws["B2"] = f"モデル：{res.feature_model}（{res.landmark_model}）"
        ws["B2"].font = Font(bold=True, size=12)
        ws.merge_cells(start_row=2, start_column=6, end_row=2, end_column=last_col)
        ws.cell(2, 6, _legend_text(legend)).alignment = Alignment(vertical="center")
        ws.row_dimensions[1].height = 24
        ws.row_dimensions[2].height = 20
        hr = 3
        ws.cell(hr, 2, "検索元")
        ws.merge_cells(start_row=hr, start_column=3, end_row=hr, end_column=5)
        ws.cell(hr, 3, "検索先が映った\nカメラ")
        for gi, g in enumerate(groups):
            c0 = 6 + 4 * gi
            ws.merge_cells(start_row=hr, start_column=c0, end_row=hr, end_column=c0 + 3)
            cell = ws.cell(hr, c0, g["head"])
            if g.get("formula"):
                cell.value = g["formula"]
                self.cache(ws, cell.coordinate, g["head"])
        if side:
            ws.cell(hr, side_col, side["head"][0])
            ws.merge_cells(start_row=hr, start_column=side_col + 1, end_row=hr, end_column=side_col + len(side["widths"]) - 1)
            ws.cell(hr, side_col + 1, side["head"][1])
        for j in range(2, last_col + 1 + (len(side["widths"]) if side else 0)):
            c = ws.cell(hr, j)
            c.font, c.alignment = Font(bold=True, size=11), CENTER
        ws.row_dimensions[hr].height = 40
        r = hr + 1
        block_starts = []
        extra_rows: list[tuple[int, int]] = []       # 全カメラの段（図の無い段）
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
                                   TextBlock(InlineFont(sz=10), f" ID{tr.track_id}（{self.ax.hms(tr.first_time)}）\n（検索元のため比較なし）")]
                    else:
                        blocks += [TextBlock(InlineFont(b=True, sz=10, color=f"FF{ACCENT}"), "\n" + SAME_MARKERS[n % len(SAME_MARKERS)][1]),
                                   TextBlock(InlineFont(sz=10), f" ID{tr.track_id}（{self.ax.hms(tr.first_time)}）")]
                ws.cell(r, 3, CellRichText(blocks)).alignment = CENTER
                for j in range(3, last_col + 1):
                    ws.cell(r, j).fill = fill
                for gi, g in enumerate(groups):
                    c0 = 6 + 4 * gi
                    if res.block(si, g["ti"]).n_src == 0:
                        ws.cell(r, c0, f"検索元に {res.th_text(res.thresholds[g['ti']])}の画像が無いので比べられない").alignment = CENTER
                        continue
                    _place(ws, g["chart"](si, bnd, same_band.get(bnd, [])), c0 - 1, r - 1, c0 + 3, r)
                if side:
                    side["band"](ws, r, side_col, si, bnd)
                r += 1
            if side and side.get("n_extra"):            # 全カメラの段（図は無く、右に全カメラの上位）
                n_x = side["n_extra"]
                extra_rows.append((r, r + n_x - 1))
                fill = PatternFill("solid", fgColor="FFEDEDED")
                ws.merge_cells(start_row=r, start_column=3, end_row=r + n_x - 1, end_column=5)
                ws.cell(r, 3, side["extra_label"]).alignment = CENTER
                ws.cell(r, 3).font = Font(bold=True, size=11)
                # 図の列の 1 つ目のまとまり（F〜I）を段ぶん結合して、注記を真ん中に（閾値が複数の以前の算出結果でも、赤枠の列には掛けない）
                ws.merge_cells(start_row=r, start_column=6, end_row=r + n_x - 1, end_column=9)
                ws.cell(r, 6, "全カメラの上位は右 →\n並びはこのシートのスコアの高い順（図は無い）").alignment = CENTER
                for k in range(n_x):
                    ws.row_dimensions[r + k].height = BAND_PT
                    for j in range(3, last_col + 1):
                        ws.cell(r + k, j).fill = fill
                    side["extra"](ws, r + k, side_col, si, k)
                r += n_x
            ws.merge_cells(start_row=r0, start_column=2, end_row=r - 1, end_column=2)
            ws.cell(r0, 2, self.source_text(src)).alignment = CENTER
        last = r - 1
        self.table_borders(ws, hr, last, block_starts, last_col, n_g, [gi for gi, g in enumerate(groups) if g.get("frame")], extra_rows)
        if side:            # カメラごとの段と全カメラの段の間に、C 列から図の右の最後の列まで太線（どちらの順位か分かるように）
            side_last = side_col + len(side["widths"]) - 1
            for a, _ in extra_rows:
                for j in range(3, side_last + 1):
                    b = ws.cell(a, j).border
                    ws.cell(a, j).border = Border(left=b.left, right=b.right, top=_side("medium", "000000"), bottom=b.bottom)
        ws.freeze_panes = "F4"
        ws.sheet_view.zoomScale = 85
        return ws, last + 2

    def source_text(self, src) -> CellRichText:
        if src.kind == "track":
            blocks = [TextBlock(InlineFont(b=True, sz=11), f"{src.camera_id}\nID{src.track_id}"),
                      TextBlock(InlineFont(sz=9), f"\n{src.video_name}" + (f"\n（{self.ax.hms(src.time)}）" if src.time is not None else ""))]
        else:
            head = f"画像\n{src.camera_id} ID{src.track_id}" if src.track is not None else "画像"
            blocks = [TextBlock(InlineFont(b=True, sz=11), head), TextBlock(InlineFont(sz=9), "\n" + Path(src.image_path).name)]
        return CellRichText(blocks)

    def table_borders(self, ws, hr: int, last: int, block_starts: list[int], last_col: int, n_groups: int,
                      frame_groups: list[int], extra_rows: list[tuple[int, int]] = ()) -> None:
        """表の罫線。extra_rows = [(全カメラの段の最初の行, 最後の行)]: 図の無い段なので、図の列（F 列から）は段の間に横線を
        引かず 1 つの枠にする（カメラの段の横線は図に隠れて見えないが、図の無い段では空のマスが並んで見えるため）。"""
        inner = {r for a, b in extra_rows for r in range(a, b + 1)}
        first = {a for a, _ in extra_rows}
        lastx = {b for _, b in extra_rows}
        group_left = {6 + 4 * gi for gi in range(n_groups)}
        group_right = {c + 3 for c in group_left}
        frame = [6 + 4 * gi for gi in frame_groups]      # 赤枠（以前の算出結果の 40px の列）
        for r in range(hr, last + 1):
            for j in range(2, last_col + 1):
                left = _side("thin") if j in ({2, 3} | group_left) else Side()
                right = _side("thin") if j in ({2, 5} | group_right) else Side()
                top = _side("medium", "000000") if (r == hr or r in block_starts) else _side("thin")
                bottom = _side("medium", "000000") if (r == hr or r == last) else _side("thin")
                if j == 2 and r != hr:              # 検索元の列（B）は検索元ごとに縦に結合しているので、中の横線は引かない
                    top = top if r in block_starts else Side()
                    bottom = bottom if r == last else Side()
                if r in inner and j >= 3:           # 全カメラの段（C〜E の名前と図の列）: 最初の行の上と最後の行の下だけ
                    top = top if r in first else Side()
                    bottom = bottom if r in lastx else Side()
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

    # ---- サマリ（上に条件、その下に同一人物の表、最後に出し方と見方） ----
    def common_info(self, unit_text: str) -> list[tuple[str, str]]:
        """条件の行（追跡ID単位・画像ペア単位で共通）。検索元はここに 1 回だけ書く（表には列を作らない）。同一人物は下の表で分かる。"""
        res = self.res
        if len(res.sources) == 1:
            s = res.sources[0]
            srcs = s.label + (f"（{s.image_path}）" if s.kind == "image" else "")
        else:
            srcs = "　".join(f"{i + 1}. {s.label}" for i, s in enumerate(res.sources)) + "（表は検索元ごとの見出しの下）"
        ths = " / ".join(f"{res.th_text(th)}: 画像 {res.counts.get(f'{th:g}', {}).get('images', 0):,} 枚・追跡ID {res.counts.get(f'{th:g}', {}).get('tracks', 0):,}"
                         for th in res.thresholds)
        info = [("検索元", srcs),
                ("単位", unit_text),
                ("比較対象フォルダ", res.gallery_dir),
                ("算出結果ファイル", self.result_path or "—"),
                ("モデル", f"特徴量 {res.feature_model} / ランドマーク {res.landmark_model}"),
                ("比較対象の画像数・追跡ID数", ths)]
        if res.target_text:
            info.append(("検索先", res.target_text + "（画像数・追跡ID数はこの範囲の数。検索元・同一人物を含む）"))
        if res.min_aspect is not None:
            info.append(("顔の縦横比率", f"顔枠の横÷縦が {res.min_aspect:g} 未満の画像は使わない（検索元・同一人物・他人のすべて。"
                                       "画像数・追跡ID数はこの条件を当てた後の数）"))
        if res.missing:
            info.append(("比較対象に無い追跡ID", "、".join(res.missing) + f"（{res.need_text()}の採用画像が無いので、同一人物・検索元に入れていない）"))
        return info

    def common_notes(self) -> list[tuple[str, str]]:
        """見方・注意のうち、検索元と同一人物の決め方（追跡ID単位・画像ペア単位で共通）。"""
        notes = [("", "検索元が追跡IDのときは、同一人物の追跡ID情報のうち検索元を含む行の追跡IDを同一人物にする。検索元の追跡ID自身は検索先に入れない")]
        if any(s.kind == "image" for s in self.res.sources):
            notes.append(("", "検索元が顔画像のときは、指定した追跡IDを同一人物にする。検索元の画像が比較対象の画像と同じなら、その画像の追跡IDは検索先に入れない"))
        return notes

    # ---- サマリの表の左の列（同一人物の追跡ID = カメラ・追跡ID・出現時間。検索元は条件の行に書くので列にしない） ----
    @staticmethod
    def left_head(ws, hr: int, second: str = "同一人物の追跡ID", sub: list[str] | None = LEFT_HEADS) -> None:
        """見出し 2 行の左の列: A〜C = second（sub があれば下の行に sub、無ければ 2 行を結合）。"""
        if sub:
            ws.merge_cells(start_row=hr, start_column=1, end_row=hr, end_column=G0 - 1)
            for j, h in enumerate(sub, 1):
                ws.cell(hr + 1, j, h)
        else:
            ws.merge_cells(start_row=hr, start_column=1, end_row=hr + 1, end_column=G0 - 1)
        ws.cell(hr, 1, second)

    def source_head_row(self, ws, r: int, si: int, last_col: int) -> int:
        """検索元が複数のときだけ、その検索元の行の前に見出しの行（検索元が 1 つなら条件の行に書いてあるので何もしない）。戻り値: 次の行。"""
        if len(self.res.sources) == 1:
            return r
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=last_col)
        c = ws.cell(r, 1, f"検索元: {self.res.sources[si].label}")
        c.font, c.fill = Font(bold=True), K_FILL
        return r + 1

    def same_cells(self, ws, r: int, t: int | None) -> None:
        """同一人物の追跡ID t を A〜C（カメラ・追跡ID・出現時間（秒まで））に書く。t = None なら「指定なし」。"""
        if t is None:
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=G0 - 1)
            ws.cell(r, 1, "（同一人物の指定なし）").alignment = CENTER
            return
        tr = self.res.tracks[t]
        ws.cell(r, 1, tr.camera_id).alignment = CENTER
        ws.cell(r, 2, _tid(tr.track_id)).alignment = CENTER
        # 秒未満は切り捨てる（Excel の h:mm:ss は四捨五入で表示するので、分布図の段の時刻（切り捨て）と 1 秒ずれないように）
        c = ws.cell(r, 3, self.ax.x(math.floor(tr.first_time)))
        c.number_format, c.alignment = self.ax.time_fmt, CENTER

    # ---- サマリの検索元の顔画像（類似確率レポートの「比較元の顔画像」と同じ: 最大 10 枚・高さ 100px・等間隔に間引く） ----
    def face_ti(self) -> int:
        """顔画像を選ぶ閾値（40px があればその列、無ければ 1 列目）。"""
        ths = self.res.thresholds
        return next((i for i, th in enumerate(ths) if abs(th - FRAME_TH) < 1e-9), 0)

    def source_faces(self, ws, r: int, tmp: Path) -> int:
        """検索元ごとに 1 行、顔画像を横に並べて貼る。戻り値: 次の行。"""
        from ..similarity_prob.report import _add_faces, _sample
        res = self.res
        ti = self.face_ti()
        ws.cell(r, 1, "検索元の顔画像").font = Font(bold=True, size=12)
        ws.cell(r + 1, 1, f"検索元ごとに、比べるのに使った画像（{res.th_text(res.thresholds[ti])}）から最大 {FACE_MAX} 枚"
                          "（多いときは時刻順に等間隔に間引く）").font = Font(size=10)
        r += 2
        ids: dict[int, list[int]] = {}
        for si, src in enumerate(res.sources):
            if src.kind == "track" and res.has_pairs:
                ids[si] = _sample([int(i) for i in res.block(si, ti).src_img if i >= 0], FACE_MAX)
        flat = [i for v in ids.values() for i in v]
        found = dict(zip(flat, res.image_paths(flat))) if flat else {}
        for si, src in enumerate(res.sources):
            ws.cell(r, 1, src.label).alignment = LEFT
            if src.kind == "image":              # 顔の高さが閾値に届かず比べていない画像は「使った画像」として出さない
                used = res.block(si, ti).n_src > 0
                paths = [Path(src.image_path)] if used else []
                why = "画像が見つからない" if used else f"{res.th_text(res.thresholds[ti])}の画像ではないので比べていない"
            elif si in ids:
                paths = [found[i] for i in ids[si] if found.get(i) is not None]
                why = "画像が見つからない" if ids[si] else f"{res.th_text(res.thresholds[ti])}の画像が無いので比べていない"
            else:
                paths, why = [], "以前の版の算出結果なので画像の情報が無い"
            ws.row_dimensions[r].height = 80             # pt（約 107px。顔画像の高さ 100px）
            if not _add_faces(ws, tmp, paths, 2, r, FACE_PX):
                ws.cell(r, 2, f"（{why}）").alignment = Alignment(vertical="center")
            r += 1
        return r + 1

    # ---- 分布図の右（類似確率レポートの「確率 上位」とカメラごとの統計の表と同じもの。並びはそのシートのスコアの高い順） ----
    def prepare_faces(self) -> None:
        """図の右に出す上位の追跡IDの顔画像（その閾値の画像の真ん中の時刻の 1 枚）のパスを、まとめて引く（版 2 はファイル名で探すので 1 回）。"""
        from ..similarity_prob.report import TOP_N, TOP_N_ALL
        res = self.res
        ti = self.face_ti()
        th = res.thresholds[ti]
        want: set[int] = set()
        for si in range(len(res.sources)):
            for m in CHART_METHODS:
                for name, idx in self.scopes(si, ti):
                    want.update(int(res.block(si, ti).targets[i]) for i in self.ranked(si, ti, m, idx)[:TOP_N_ALL if name is None else TOP_N])
        ids = {}
        if res.has_pairs:
            for t in sorted(want):
                imgs = np.flatnonzero((res.img_track == t) & (res.img_height >= th))
                if len(imgs):
                    ids[t] = int(imgs[len(imgs) // 2])
        paths = res.image_paths(list(ids.values())) if ids else []
        self.face_of = {t: p for t, p in zip(ids, paths) if p is not None}
        self.face_files: dict[Path, tuple[Path, int, int] | None] = {}

    def scopes(self, si: int, ti: int) -> list[tuple[str | None, list[int]]]:
        """(カメラ, そのカメラの検索先) を段の順に。最後に (None = 全カメラ, 全部)。"""
        blk = self.res.block(si, ti)
        cam_of = [self.res.tracks[int(t)].camera_id for t in blk.targets]
        return [(cam, [i for i, c in enumerate(cam_of) if c == cam]) for cam in self.cams] + [(None, list(range(len(cam_of))))]

    def ranked(self, si: int, ti: int, m: str, idx: list[int]) -> list[int]:
        """idx を方法 m のスコアの高い順に（同点は登場の早い順。類似確率の top_rows と同じ決め方）。"""
        v, times, targets = self.layout[(si, ti)]["vals"][m], self.layout[(si, ti)]["times"], self.res.block(si, ti).targets
        return sorted(idx, key=lambda i: (-v[i], times[i], int(targets[i])))

    def side_spec(self, m: str, tmp: Path) -> dict:
        """dist_sheet に渡す図の右の定義（統計 1 列 + 上位 TOP_N 列。全カメラは TOP_N_ALL 件を TOP_N 件ずつの段にする）。"""
        from ..similarity_prob.report import TOP_N, TOP_N_ALL
        ti = self.face_ti()
        lab = self.label(m)
        return {"widths": [24] + [14] * TOP_N, "n_extra": math.ceil(TOP_N_ALL / TOP_N), "extra_label": f"全カメラまとめた上位\n（1〜{TOP_N_ALL} 位）",
                "head": [f"そのカメラの{lab}", f"{lab}の高い順の上位 {TOP_N} 件（顔画像 1 枚。赤 = 同一人物として指定した追跡ID）"],
                "band": lambda ws, r, c0, si, bnd: self.side_row(ws, r, c0, si, ti, m, self.cams[bnd], 0, tmp),
                "extra": lambda ws, r, c0, si, k: self.side_row(ws, r, c0, si, ti, m, None, k, tmp)}

    def side_row(self, ws, r: int, c0: int, si: int, ti: int, m: str, cam: str | None, part: int, tmp: Path) -> None:
        """図の右の 1 段: c0 = 統計（part 0 だけ）、c0+1〜 = 上位（part 番目の TOP_N 件）。cam = None は全カメラ。"""
        from ..similarity_prob.report import TOP_N, TOP_N_ALL
        res = self.res
        blk = res.block(si, ti)
        if blk.n_src == 0:
            return
        idx = dict(self.scopes(si, ti))[cam]
        v, times, same = self.layout[(si, ti)]["vals"][m], self.layout[(si, ti)]["times"], res.same_set(si)
        if part == 0:
            if idx:
                arr = np.array([v[i] for i in idx])
                oth = [v[i] for i in idx if int(blk.targets[i]) not in same]
                lines = [TextBlock(InlineFont(sz=9), f"件数 {len(idx):,}\n最高 {arr.max():.3f} / 最低 {arr.min():.3f}\n"
                                                    f"平均 {arr.mean():.3f} / 中央値 {np.median(arr):.3f}\n"
                                                    + (f"他人の最高 {max(oth):.3f}" if oth else "他人なし"))]
                reds = [i for i in sorted(idx, key=lambda i: (self.band(blk.targets[i]), times[i])) if int(blk.targets[i]) in same]
                if reds:
                    lines.append(TextBlock(InlineFont(sz=9, b=True, color=f"FF{ACCENT}"), "\n同一人物 " + " / ".join(
                        f"ID{res.tracks[int(blk.targets[i])].track_id} {v[i]:.3f}" for i in reds)))
                ws.cell(r, c0, CellRichText(lines)).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            else:
                ws.cell(r, c0, "（このカメラの検索先なし）").alignment = Alignment(vertical="center")
        n = TOP_N_ALL if cam is None else TOP_N
        top = self.ranked(si, ti, m, idx)[:n][part * TOP_N:(part + 1) * TOP_N]
        for j, i in enumerate(top):
            rank = part * TOP_N + j + 1
            t = int(blk.targets[i])
            tr = res.tracks[t]
            red = t in same
            cell = ws.cell(r, c0 + 1 + j, f"{rank}位 ID{tr.track_id}\n{tr.video_name}\n{self.ax.hms(times[i])}\n{v[i]:.3f}")
            cell.alignment = Alignment(horizontal="center", vertical="bottom", wrap_text=True)
            cell.font = Font(size=9, bold=red, color=f"FF{ACCENT}" if red else None)
            self.place_face(ws, tmp, self.face_of.get(t), c0 + 1 + j, r)

    def place_face(self, ws, tmp: Path, path: Path | None, col: int, row: int, height: int = 56) -> None:
        """セルの上の方に顔画像を 1 枚（横は真ん中）。同じ画像は 1 回だけ縮小する。"""
        from openpyxl.drawing.image import Image as XLImage
        from openpyxl.drawing.spreadsheet_drawing import OneCellAnchor
        from openpyxl.drawing.xdr import XDRPositiveSize2D
        from PIL import Image as PILImage
        if path is None:
            return
        if path not in self.face_files:
            try:
                with PILImage.open(path) as im:
                    im = im.convert("RGB")
                    dw = max(round(im.width * height / im.height), 1)
                    f = tmp / f"top_{len(self.face_files)}.jpg"
                    im.resize((dw * 2, height * 2)).save(f, quality=90)     # 表示の 2 倍で保存（類似確率と同じ）
                    self.face_files[path] = (f, dw, height)
            except (OSError, ValueError):
                self.face_files[path] = None
        got = self.face_files[path]
        if got is None:
            return
        f, dw, h = got
        col_px = int((ws.column_dimensions[get_column_letter(col)].width or 8.43) * 7 + 5)
        img = XLImage(str(f))
        img.width, img.height = dw, h
        img.anchor = OneCellAnchor(_from=AnchorMarker(col=col - 1, colOff=pixels_to_EMU(max((col_px - dw) // 2, 2)), row=row - 1,
                                                      rowOff=pixels_to_EMU(3)),
                                   ext=XDRPositiveSize2D(pixels_to_EMU(dw), pixels_to_EMU(h)))
        ws.add_image(img)

    @staticmethod
    def write_rows(ws, r: int, rows, bold_label: bool = True) -> int:
        """(見出し, 文) を A 列・B 列に 1 行ずつ書く（文は折り返さず右のセルにはみ出させる）。戻り値: 次の行。"""
        for a, b in rows:
            if a:
                ws.cell(r, 1, a).font = Font(bold=bold_label)
            ws.cell(r, 2, b).alignment = Alignment(vertical="top")
            r += 1
        return r

    def build_summary(self, tmp: Path) -> None:
        res, ks = self.res, self.ks
        ws = self.wb.active
        ws.title = SHEET_SUM
        meths = list(METHODS)
        multi = len(res.thresholds) > 1
        groups = [(ti, m) for ti in range(len(res.thresholds)) for m in meths]
        ws["A1"] = "類似スコアレポート（追跡ID単位）"
        ws["A1"].font = Font(bold=True, size=14)
        for j, w in enumerate(SUM_LEFT_WIDTHS + [9, 9, 7] * len(groups), 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        # k（上位k%平均。3 つ）
        for i, m in enumerate(TOPK_METHODS):
            r = 3 + i
            ws.cell(r, 1, f"上位k%平均の k{i + 1}（%）").font = Font(bold=True)
            c = ws.cell(r, 2, float(ks[i]))
            c.fill, c.font, c.alignment = K_FILL, Font(bold=True, size=12), Alignment(horizontal="left")
            c.border = Border(*(_side("medium", "000000"),) * 4)
        if self.formula:
            note = ("← この 3 つの数（0 より大きく 100 以下）を書き換えると、上位k%平均の表・一覧・分布図が変わる"
                    "（分布図のシート名は出力時の k のまま。保護ビューのときは「編集を有効にする」を押してから）")
            dv = DataValidation(type="decimal", operator="between", formula1="0.000001", formula2="100", showErrorMessage=True,
                                errorTitle="k の値", error="0 より大きく 100 以下の数を入れてください")
            ws.add_data_validation(dv)
            dv.add("B3:B5")
        else:
            note = (f"← 組の数（{res.total_pairs():,}）が「類似度データ」に置ける数（約 105 万 × {MAX_DATA_COLS} 列）を超えるので、"
                    "上位k%平均は出力時の k で計算した値（Excel 上では変えられない）。k を変えるときは、アプリの類似スコアレポート出力で k を指定して出力し直す")
        ws["C3"] = note
        ws["C3"].font = Font(size=10, color=f"FF{INK2}")
        r = self.write_rows(ws, 7, self.common_info("追跡ID単位（検索元 × 検索先の追跡IDごとに、画像ペアの類似度を 1 つのスコアにまとめる）")
                            + [("代表ベクトルのマージ単位", f"{res.merge_sec:g} 秒")])
        # 同一人物の追跡IDの表（方法ごとに スコア・差・順位）
        r += 1
        ws.cell(r, 1, "同一人物の追跡IDのスコア・他人の最高との差・順位").font = Font(bold=True, size=12)
        ws.cell(r + 1, 1, "順位 = 検索先の他人の追跡IDの中で何位か（同一人物の他の追跡IDは数えない。同点は上位）。差 = スコア − 他人の最高（全カメラ）。"
                          "差が負なら他人に負けている（赤）。順位 1 位は緑。出現時間 = " + self.time_note()).font = Font(size=10)
        hr = r + 2
        self.left_head(ws, hr)
        for g, (ti, m) in enumerate(groups):
            c0 = G0 + 3 * g
            ws.merge_cells(start_row=hr, start_column=c0, end_row=hr, end_column=c0 + 2)
            suffix = f"（{res.th_text(res.thresholds[ti])}）" if multi else ""
            cc = ws.cell(hr, c0, self.label(m) + suffix)
            if m in TOPK_METHODS and self.formula:
                cc.value = self.label_formula(m, suffix)
                self.cache(ws, cc.coordinate, self.label(m) + suffix)
            for j, h in enumerate(["スコア", "差", "順位"]):
                ws.cell(hr + 1, c0 + j, h)
        last_col = G0 - 1 + 3 * len(groups)
        for rr in (hr, hr + 1):
            for j in range(1, last_col + 1):
                c = ws.cell(rr, j)
                c.font, c.fill, c.alignment = Font(bold=True, color="FFFFFFFF"), HEAD_FILL, CENTER
        rows = []                                   # (検索元の番号, 同一人物の追跡ID or None)
        for si, src in enumerate(res.sources):
            same = sorted(src.same, key=lambda t: (self.band_of[res.tracks[t].camera_id], res.tracks[t].first_time, t))
            rows += [(si, t) for t in same] or [(si, None)]
        r = hr + 2
        r_a = r
        prev = None
        for si, t in rows:
            if si != prev:
                r = self.source_head_row(ws, r, si, last_col)
                prev = si
            self.same_cells(ws, r, t)
            for g, (ti, m) in enumerate(groups):
                lay = self.layout[(si, ti)]
                local = {int(x): i for i, x in enumerate(res.block(si, ti).targets)}
                i = local.get(t) if t is not None else None
                v = lay["vals"][m]
                for j, kind in enumerate(("score", "diff", "rank")):
                    cell = ws.cell(r, G0 + 3 * g + j)
                    if i is None or (kind != "score" and not lay["others"]):
                        cell.value, cell.alignment = "—", CENTER
                        continue
                    own = float(v[i])
                    oth = np.array([v[x] for x in lay["others_idx"]])
                    row_ref = f"{_q(self.list_name)}!{LIST_COL[m]}{lay['rows'][i]}"
                    if lay["others"]:
                        a, b = lay["others"]
                        rng = f"{_q(self.list_name)}!${LIST_COL[m]}${a}:${LIST_COL[m]}${b}"
                    if kind == "score":
                        val, f, fmt = own, f"={row_ref}", "0.000"
                    elif kind == "diff":
                        val, f, fmt = own - float(oth.max()), f"={row_ref}-MAX({rng})", "+0.000;-0.000;0.000"
                    else:
                        val, f, fmt = rank_among_others(own, oth), f"=1+SUMPRODUCT(--({rng}>{row_ref}))", "0"
                    cell.number_format = fmt
                    if m in TOPK_METHODS and self.formula:
                        cell.value = f
                        self.cache(ws, cell.coordinate, val)
                    else:
                        cell.value = val
            r += 1
        # 色: 差が負は赤、順位 1 位は緑・2 位以下は赤（「—」（文字）は Excel では数より大きいとみなされるので数だけに当てる）
        if r > r_a:
            for g in range(len(groups)):
                for j, rules in ((1, [("<0", BAD_FILL)]), (2, [("=1", GOOD_FILL), (">1", BAD_FILL)])):
                    col = get_column_letter(G0 + 3 * g + j)
                    top = f"{col}{r_a}"
                    for cond, fill in rules:
                        ws.conditional_formatting.add(f"{col}{r_a}:{col}{r - 1}",
                                                      FormulaRule(formula=[f"AND(ISNUMBER({top}),{top}{cond})"], fill=fill))
        # 検索元の顔画像・スコアの出し方・見方
        r = self.source_faces(ws, r + 1, tmp)
        ws.cell(r, 1, "スコアの出し方").font = Font(bold=True, size=12)
        ks_text = " / ".join(f"{_fmt_k(k)}%" for k in ks)
        how = [(METHODS[m], _note(m)) for m in ("max", "mean", "median")]
        how += [(f"上位k%平均（k = {ks_text}）", _note("topk") + "。k はサマリの B3〜B5" + ("（書き換えられる）" if self.formula else "")),
                (METHODS["rep"], _note("rep"))]
        r = self.write_rows(ws, r + 1, how)
        r += 1
        ws.cell(r, 1, "見方・注意").font = Font(bold=True, size=12)
        sheets = "・".join(self.sheet_name(m) for m in CHART_METHODS)
        self.write_rows(ws, r + 1, [
            ("", f"分布図のシート（{sheets}）: 行 = 検索元 × 検索先が映ったカメラ。"
                 "点 = 検索先の追跡ID 1 つ（赤 = 同一人物として指定した追跡ID、灰 = 他人）"),
            ("", "分布図のシートの図の右: そのカメラの統計（件数・最高・最低・平均・中央値・他人の最高・同一人物）と、そのシートのスコアの"
                 "高い順の上位 10 件（顔画像つき）。各検索元の下の「全カメラ」の段に全カメラの上位 50 件。類似確率レポートの「確率 上位」と同じ件数"
                 "（類似確率は類似度の平均から確率を出すので、平均値のシートの並びは確率の高い順と同じ）"),
            *self.common_notes(),
            ("", f"「{self.list_name}」（一覧。シート名 = 検索元）は分布図のデータ（グラフが行の位置を参照している）なので、並べ替えないこと（並べ替えるときは別のシートにコピーしてから）"),
            ("", "「図の補助」「類似度データ」はグラフと上位k%平均の計算に使う隠しシート（シート見出しの右クリック →「再表示」で見られる）"),
        ])
        ws.freeze_panes = get_column_letter(G0) + "1"
        for m in TOPK_METHODS:
            self.wb.defined_names[K_NAMES[m]] = DefinedName(K_NAMES[m], attr_text=f"{_q(SHEET_SUM)}!{K_CELLS[m]}")

    def build(self, path: Path) -> None:
        self.build_list()
        self.build_aux()
        self.prepare_faces()
        with tempfile.TemporaryDirectory() as tmp:          # 顔画像は保存時に読まれるので、保存が終わるまで消さない
            for m in CHART_METHODS:
                self.method_sheet(m, Path(tmp))
            self.build_summary(Path(tmp))
            if self.formula:
                ds = self.wb.create_sheet(SHEET_DATA)
                ds["A1"] = "累積和"
            # シートの並び: サマリ / 分布図 7 枚（方法ごと。最大値が先頭）/ 一覧 / 図の補助（隠す）/ 類似度データ（隠す）
            order = ([SHEET_SUM] + [self.sheet_name(m) for m in CHART_METHODS] + [self.list_name, SHEET_AUX]
                     + ([SHEET_DATA] if self.formula else []))
            self.wb._sheets = [self.wb[n] for n in order]
            _finish_sheets(self.wb, SHEET_SUM, hidden=(SHEET_AUX, SHEET_DATA))
            self.wb.calculation.fullCalcOnLoad = True
            path.parent.mkdir(parents=True, exist_ok=True)
            self.wb.save(path)
        cols = [np.concatenate(c) if c else np.zeros(0) for c in self.data_cols]
        _postprocess(path, self.cached, cols if self.formula else None)


def _finish_sheets(wb, active: str, hidden=()) -> None:
    """開いたときのシート（active）を選び、補助のシートを隠す（隠したシートは選べないので先に active を決める）。"""
    names = [ws.title for ws in wb.worksheets]
    wb.active = names.index(active)
    for ws in wb.worksheets:
        ws.sheet_view.tabSelected = ws.title == active
        if ws.title in hidden:
            ws.sheet_state = "hidden"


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


def _postprocess(path: Path, cached: dict[str, dict[str, object]], data: list[np.ndarray] | None, streams: dict | None = None) -> None:
    """streams = シート名 → 関数（openpyxl が書いたそのシートの XML → 置き換える XML のバイト列を少しずつ返す）。行の多いシート用。"""
    fd, name = tempfile.mkstemp(suffix=".xlsx", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    streams = streams or {}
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
                if sheet_of.get(fn) in streams:
                    src = z.read(fn).decode("utf-8")
                    with out.open(item, "w", force_zip64=True) as f:
                        for chunk in streams[sheet_of[fn]](src):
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


def report_filename(now: datetime | None = None, unit: str = "track", tag: str = "") -> str:
    """unit = "track"（追跡ID単位）/ "pair"（画像ペア単位。名前に「画像ペア」を付けて区別する）。tag = 検索元（result.source_tag）。"""
    now = now or datetime.now()
    return f"類似スコアレポート_{'画像ペア_' if unit == 'pair' else ''}{tag + '_' if tag else ''}{now:%Y%m%d}_{now:%H%M%S}.xlsx"


def k_adjustable(res: ScoreResult, rows_per_col: int = MAX_DATA_ROWS) -> bool:
    """Excel 上で k を変えられる（類似度データに組の累積和が収まる）か。検索先 1 つぶんは列をまたがないので、
    列ごとに最大で「一番大きい検索先の組数 − 1」だけ余ることを見込む。"""
    big = max((int(np.max(np.diff(b.offsets))) for b in res.blocks.values() if len(b.offsets) > 1), default=0)
    return res.total_pairs() <= MAX_DATA_COLS * (rows_per_col - max(big - 1, 0))


def write_score_report(path: Path | str, res: ScoreResult, topk_pcts=None, result_path: str = "",
                       formula: bool | None = None, rows_per_col: int = MAX_DATA_ROWS) -> dict:
    """算出結果 res を Excel に書く。topk_pcts = 上位k%平均の k（3 つ。None なら算出時の k）。
    formula = None なら、組の累積和が類似度データ（1 列 約 105 万 × 最大 MAX_DATA_COLS 列）に収まるときだけ、
    k を Excel 上で変えられる数式にする。rows_per_col = 類似度データの 1 列に置く数（テスト用）。
    戻り値: {"formula": 数式にしたか, "charts": 分布図の数, "list_rows": 一覧の行数, "data_values": 類似度データの数, "data_cols": 列の数}"""
    path = Path(path)
    ks = check_topk_pcts(res.topk_pcts if topk_pcts is None else topk_pcts)
    if formula is None:
        formula = k_adjustable(res, rows_per_col)
    elif formula and not k_adjustable(res, rows_per_col):
        raise ValueError(f"組の数 {res.total_pairs():,} が多すぎて、Excel 上で k を変えられる形にできません")
    w = _Writer(res, ks, result_path, formula)
    w.rows_per_col = rows_per_col
    w.build(path)
    n_charts = sum(1 for si in range(len(res.sources)) for ti in range(len(res.thresholds)) if res.block(si, ti).n_src) * len(w.cams) * len(CHART_METHODS)    # 分布図シートのグラフの数
    return {"formula": formula, "charts": n_charts, "list_rows": w.n_list_rows, "data_values": w.n_data,
            "data_cols": len(w.data_cols) if formula else 0}
