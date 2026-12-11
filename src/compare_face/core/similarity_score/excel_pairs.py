r"""類似スコアレポート（画像ペア単位）の Excel の書き出し。

追跡ID単位（excel.py）と同じ算出結果（版 2 以降）から、検索元の画像 1 枚 × 検索先の画像 1 枚の組を 1 点・1 行にして出す。
値は画像ペアの類似度そのもの（平均値などにまとめない）。順位は、同じ検索元の他人の画像ペアの中で何位か（同一人物の他の追跡IDの組は
数えない。同点は上位）。使う画像（採用基準・顔の高さ）と同一人物の指定は追跡ID単位と同じで、追跡ID単位の「平均値」は、この一覧の
その追跡IDの組の類似度の平均と同じ値になる。
見るシートは 4 枚: サマリ（上に条件（検索元を含む）、同一人物の追跡ID = カメラ・追跡ID・出現時間の表、検索元の顔画像）/ 本人の画像ペア /
分布図 / 一覧（シート名 = 検索元: カメラ_動画_追跡ID。検索元が複数なら「一覧」）。
図の補助は隠しシート（グラフが参照するので消さない）。
- 一覧 = 全部の画像ペア（分布図の点のデータ。A さん 7 検索元・40px 以上で約 33 万行）。行が多いので、保存後に XML を直接書く。
  分布図はこの行の位置を参照するので並べ替えないこと。Excel の 1 シート（1,048,575 行）に収まらなければ出さない（ValueError）。
"""
from __future__ import annotations

import math
import re
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from openpyxl.chart import Reference, ScatterChart
from openpyxl.formatting.rule import FormulaRule
from openpyxl.utils import get_column_letter

from .excel import (
    ACCENT, BAD_FILL, CENTER, G0, GOOD_FILL, HEAD_FILL, INK, INK2, LEFT_HEADS, OTHER, SAME_MARKERS, SUM_LEFT_WIDTHS, FRAME_TH,
    _finish_sheets, _postprocess, Font, _new_workbook, list_sheet_name, _scatter, _scope_note, _series, _th_title, _th_word, _tid,
    _TimeAxis, _Writer,
)
from .result import ScoreResult
from .scores import pair_same_stats, ranks_among_others

SHEET_SUM, SHEET_SAME, SHEET_DIST, SHEET_LIST, SHEET_AUX = "サマリ", "本人の画像ペア", "分布図", "一覧", "図の補助"
MAX_LIST_ROWS = 1_048_576 - 1           # 一覧に置ける画像ペアの数（1 行目は見出し）
LIST_HEADS = ["検索元", "閾値", "検索元の画像", "カメラID", "動画", "追跡ID", "画像", "時刻", "同一人物", "類似度"]
COL_X, COL_Y = 8, 10                    # 一覧の 時刻（H）・類似度（J）。分布図の横・縦
SUM_HEADS = ["組数", "最高", "中央値", "最低", "他人の最高との差", "最良の順位", "最悪の順位", "1 位の組数"]
SRC_HEADS = ["検索元の画像数", "画像ペアの数", "本人の組数", "他人の組数", "他人の最高", "他人の最高の画像", "他人の平均"]
SAME_HEADS = ["検索元", "閾値", "検索元の画像", "カメラID", "動画", "追跡ID", "画像", "時刻", "類似度", "他人の中の順位", "他人の最高との差"]
_CHUNK = 20_000                         # 一覧の XML を作る行数の単位


def _head(ws, r: int, c: int, text: str) -> None:
    cell = ws.cell(r, c, text)
    cell.font, cell.fill, cell.alignment = Font(bold=True, color="FFFFFFFF"), HEAD_FILL, CENTER


class _PairWriter(_Writer):
    def __init__(self, res: ScoreResult, result_path: str):     # _Writer.__init__ は追跡ID単位のスコアから軸を決めるので呼ばない
        self.res, self.ks, self.result_path, self.formula = res, tuple(res.topk_pcts), result_path, False
        self.list_name = list_sheet_name(res)          # 一覧のシート名 = 検索元（追跡ID単位と同じ）
        self.cams = res.camera_order()
        self.band_of = {c: i for i, c in enumerate(self.cams)}
        self.cached: dict[str, dict[str, object]] = {}
        self.views = {key: res.pair_view(*key) for key in sorted(res.blocks)}
        secs = [s.time for s in res.sources if s.time is not None] + [float(t) for t in res.img_time]
        self.ax = _TimeAxis(secs)
        lows = [-0.25] + [float(v.sims.min()) for v in self.views.values() if len(v)]
        self.y0, self.y1 = min(-0.25, math.floor(min(lows) * 4) / 4), 1.0
        self.wb = _new_workbook()
        self.track_band = np.array([self.band_of[t.camera_id] for t in res.tracks], np.int32)
        self.track_first = np.array([t.first_time for t in res.tracks], np.float64)
        self.img_x = np.array([self.ax.x(float(s)) for s in res.img_time], np.float64)

    def src_image(self, si: int, img: int) -> str:
        return self.res.image_label(int(img), self.res.sources[si].image_path)

    # ---- 一覧（全部の画像ペア。行は保存後に XML で書く） ----
    def build_list(self) -> None:
        res = self.res
        ws = self.wb.create_sheet(self.list_name)
        self.ls = ws
        for j, (h, w) in enumerate(zip(LIST_HEADS, [26, 10, 30, 9, 18, 8, 30, 19, 8, 9]), 1):
            _head(ws, 1, j, h)
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.row_dimensions[1].height = 30
        ws.freeze_panes = "A2"
        ws.cell(2, COL_X, 0.0).number_format = self.ax.cell_fmt      # 書式の番号を取るための仮の行（保存後に全行を書き直す）
        ws.cell(2, COL_Y, 0.0).number_format = "0.0000"
        r = 2
        self.layout: dict[tuple[int, int], dict] = {}
        self.order: list[tuple[int, int, np.ndarray]] = []
        for (si, ti), pv in self.views.items():
            band = self.track_band[pv.track] if len(pv) else np.zeros(0, np.int32)
            tt = res.img_time[pv.tgt_img] if len(pv) else np.zeros(0)
            oth = np.flatnonzero(~pv.same)
            oth = oth[np.lexsort((pv.tgt_img[oth], pv.src_img[oth], tt[oth], band[oth]))]     # カメラ → 時刻 → 画像の順
            sam = np.flatnonzero(pv.same)
            sam = sam[np.lexsort((pv.src_img[sam], tt[sam], pv.track[sam], self.track_first[pv.track[sam]], band[sam]))]
            lay = {"band_others": {}, "same_rows": {}}
            bo = band[oth]
            for b in range(len(self.cams)):
                pos = np.flatnonzero(bo == b)
                if len(pos):
                    lay["band_others"][b] = (r + int(pos[0]), r + int(pos[-1]), oth[pos])
            r_s = r + len(oth)
            for b, t in dict.fromkeys(zip(band[sam].tolist(), pv.track[sam].tolist())):
                pos = np.flatnonzero((band[sam] == b) & (pv.track[sam] == t))
                lay["same_rows"][(b, t)] = (r_s + int(pos[0]), r_s + int(pos[-1]))
            self.layout[(si, ti)] = lay
            self.order.append((si, ti, np.concatenate([oth, sam])))
            r += len(pv)
        self.n_list_rows = r - 2

    def list_stream(self, xml: str):
        """openpyxl が書いた一覧の XML（見出しと仮の行）の sheetData を、全部の画像ペアの行に置き換える。"""
        res = self.res

        def style(ref: str) -> str:
            m = re.search(rf'<c r="{ref}"[^>]*?\ss="(\d+)"', xml)
            return f' s="{m.group(1)}"' if m else ""

        sx, sy = style(f"{get_column_letter(COL_X)}2"), style(f"{get_column_letter(COL_Y)}2")
        head, rest = xml.split("<sheetData>", 1)
        row1 = re.search(r'<row r="1"[^>]*>.*?</row>', rest, re.S).group(0)
        tail = rest.split("</sheetData>", 1)[1]
        head = re.sub(r'<dimension ref="[^"]*"\s*/>', f'<dimension ref="A1:J{self.n_list_rows + 1}"/>', head)
        yield (head + "<sheetData>" + row1).encode("utf-8")

        def s_cell(col: str, r: int, text: str) -> str:
            return f'<c r="{col}{r}" t="inlineStr"><is><t>{text}</t></is></c>' if text else ""

        cam = [escape(t.camera_id) for t in res.tracks]
        vid = [escape(t.video_name) for t in res.tracks]
        tid = [_tid(t.track_id) for t in res.tracks]
        names = [escape(str(n)) for n in res.img_name]
        xs = [repr(float(x)) for x in self.img_x.tolist()]          # numpy の repr（np.float64(…)）にしない
        r = 2
        for si, ti, idx in self.order:
            pv = self.views[(si, ti)]
            src = escape(res.sources[si].label)
            th = escape(res.th_text(res.thresholds[ti]))
            src_names = {int(i): escape(self.src_image(si, i)) for i in np.unique(pv.src_img)}
            for a in range(0, len(idx), _CHUNK):
                part = idx[a:a + _CHUNK]
                rows = []
                for p, sim, s_img, t_img, t in zip(part.tolist(), pv.sims[part].tolist(), pv.src_img[part].tolist(),
                                                   pv.tgt_img[part].tolist(), pv.track[part].tolist()):
                    v = tid[t]
                    tid_cell = f'<c r="F{r}"><v>{v}</v></c>' if isinstance(v, int) else s_cell("F", r, escape(v))
                    rows.append(f'<row r="{r}">' + s_cell("A", r, src) + s_cell("B", r, th) + s_cell("C", r, src_names[s_img])
                                + s_cell("D", r, cam[t]) + s_cell("E", r, vid[t]) + tid_cell + s_cell("G", r, names[t_img])
                                + f'<c r="H{r}"{sx}><v>{xs[t_img]}</v></c>'
                                + (s_cell("I", r, "○") if pv.same[p] else "")
                                + f'<c r="J{r}"{sy}><v>{sim!r}</v></c></row>')
                    r += 1
                yield "".join(rows).encode("utf-8")
        yield ("</sheetData>" + tail).encode("utf-8")

    # ---- 図の補助（このカメラの他人の画像ペアの最高・平均・検索元の時刻） ----
    def build_aux(self) -> None:
        res = self.res
        ws = self.wb.create_sheet(SHEET_AUX)
        self.aux = ws
        heads = ["単位", "検索元", "閾値", "カメラ", "横軸の左", "横軸の右", "他人の最高", "他人の最高", "他人の平均", "他人の平均",
                 "他人の最高の時刻", "他人の最高の追跡ID", "ラベル", "他人の組数", "検索元の時刻", "検索元の時刻", "縦軸の下", "縦軸の上"]
        for j, h in enumerate(heads, 1):
            _head(ws, 1, j, h)
            ws.column_dimensions[get_column_letter(j)].width = 12
        ws.column_dimensions["B"].width = 26
        ws.column_dimensions["M"].width = 22
        ws.freeze_panes = "A2"
        h = 2
        self.aux_row: dict[tuple[int, int, int], int] = {}
        for (si, ti), pv in self.views.items():
            src = res.sources[si]
            lay = self.layout[(si, ti)]
            for bnd, cam in enumerate(self.cams):
                for j, val in enumerate(["画像ペア", src.label, res.th_text(res.thresholds[ti]), cam, self.ax.lo, self.ax.hi], 1):
                    ws.cell(h, j, val)
                bo = lay["band_others"].get(bnd)
                if bo:
                    ids = bo[2]
                    v = pv.sims[ids].astype(np.float64)
                    imax = int(np.argmax(v))
                    mx, mean = float(v[imax]), float(v.mean())
                    t_img = int(pv.tgt_img[ids[imax]])
                    t_mx = float(res.img_time[t_img])
                    tr = res.tracks[int(pv.track[ids[imax]])]
                    label = f"他人の最高 ID{tr.track_id} {self.ax.hm(t_mx)}"
                    for cl, val in zip("GHIJKLMN", (mx, mx, mean, mean, float(self.img_x[t_img]), f"ID{tr.track_id}", label, len(ids))):
                        ws[f"{cl}{h}"] = val
                    ws[f"K{h}"].number_format = self.ax.cell_fmt
                if src.track is not None and src.time is not None and src.camera_id == cam:
                    for cl, val in zip("OPQR", (self.ax.x(src.time), self.ax.x(src.time), self.y0, self.y1)):
                        ws[f"{cl}{h}"] = val
                for cl in "EFOP":
                    ws[f"{cl}{h}"].number_format = self.ax.cell_fmt
                self.aux_row[(si, ti, bnd)] = h
                h += 1

    # ---- 分布図 ----
    def legend_items(self) -> list:
        n_same = max((len(v) for si in range(len(self.res.sources)) for v in self.same_by_band(si).values()), default=0)
        syms = "".join(s[1] for s in SAME_MARKERS[:max(1, min(n_same, len(SAME_MARKERS)))])
        return [(syms, ACCENT, "同一人物の追跡IDの画像ペア（カメラごとに時刻の早い追跡IDから）"), ("┆", ACCENT, "検索元の時刻"),
                ("●", OTHER, "他人の画像ペア"), ("○", INK, "このカメラの他人の画像ペアの最高"), ("- -", INK2, "その類似度"),
                ("···", INK2, "このカメラの他人の画像ペアすべての平均")]

    def pair_chart(self, si: int, ti: int, bnd: int, same_tracks: list[tuple[int, int, bool]]) -> ScatterChart:
        res = self.res
        lay = self.layout[(si, ti)]
        ls, aux = self.ls, self.aux
        c = _scatter(self.ax, self.y0, self.y1)
        h = self.aux_row[(si, ti, bnd)]
        bo = lay["band_others"].get(bnd)
        if bo:
            a, b, _ = bo
            _series(c, Reference(ls, min_col=COL_X, min_row=a, max_row=b), Reference(ls, min_col=COL_Y, min_row=a, max_row=b),
                    title="他人の画像ペア", marker=("circle", 2, OTHER, OTHER))
            _series(c, Reference(aux, min_col=5, max_col=6, min_row=h, max_row=h), Reference(aux, min_col=7, max_col=8, min_row=h, max_row=h),
                    title="このカメラの他人の最高類似度", line=(INK2, 0.9, "dash"))
            _series(c, Reference(aux, min_col=5, max_col=6, min_row=h, max_row=h), Reference(aux, min_col=9, max_col=10, min_row=h, max_row=h),
                    title="このカメラの他人すべての平均", line=(INK2, 0.9, "sysDot"))
        src = res.sources[si]
        if src.track is not None and src.time is not None and src.camera_id == self.cams[bnd]:
            _series(c, Reference(aux, min_col=15, max_col=16, min_row=h, max_row=h), Reference(aux, min_col=17, max_col=18, min_row=h, max_row=h),
                    title="検索元の時刻", line=(ACCENT, 1.0, "sysDash"))
        for t, n, is_src in same_tracks:
            rr = lay["same_rows"].get((bnd, t))
            if is_src or rr is None:          # 検索元自身（比べない）・この閾値では画像が無い
                continue
            sym, _, size = SAME_MARKERS[n % len(SAME_MARKERS)]
            edge = ACCENT if sym in ("x", "star") else "FFFFFF"
            _series(c, Reference(ls, min_col=COL_X, min_row=rr[0], max_row=rr[1]), Reference(ls, min_col=COL_Y, min_row=rr[0], max_row=rr[1]),
                    title=f"ID{res.tracks[t].track_id}", marker=(sym, max(4, size - 2), ACCENT, edge))
        if bo:                  # 他人の最高の点（名前を上に出す）。最後に足して手前に描く
            _series(c, Reference(aux, min_col=11, min_row=h), Reference(aux, min_col=7, min_row=h),
                    title_ref=f"'{SHEET_AUX}'!$M${h}", marker=("circle", 7, None, INK), label="t")
        return c

    def build_dist(self) -> None:
        res = self.res
        multi = len(res.thresholds) > 1
        groups = [{"head": f"画像ペアの類似度（{res.th_text(th)}の画像・総追跡ID数：{res.counts.get(f'{th:g}', {}).get('tracks', 0):,}）",
                   "ti": ti, "frame": multi and abs(th - FRAME_TH) < 1e-9,
                   "chart": lambda si, bnd, same, ti=ti: self.pair_chart(si, ti, bnd, same)} for ti, th in enumerate(res.thresholds)]
        ws, r = self.dist_sheet(SHEET_DIST, f"画像ペアの類似度の分布図（{_th_title(res)}）", self.legend_items(), groups)
        w = _th_word(res)
        for t in ["1 点 = 画像ペア 1 組（検索元の画像 1 枚 × 検索先の画像 1 枚）。横 = 検索先の画像の時刻、縦 = 類似度（平均値などにまとめない）",
                  f"顔の高さ: その高さ{w}画像だけを、検索元・同一人物・他人のすべてで使う（追跡ID単位と同じ）。総追跡ID数 = その高さ{w}画像のある追跡ID"
                  f"{_scope_note(res)}",
                  "段 = 検索先が映ったカメラ。○ = そのカメラの他人の画像ペアの中で類似度が一番高いもの、破線 = その類似度、"
                  "点線 = そのカメラの他人の画像ペアすべての平均。赤の縦の点線 = 検索元の追跡IDの時刻（自分とは比べないので点は無い）"]:
            ws.cell(r, 2, t).font = Font(size=10)
            r += 1

    # ---- サマリ ----
    def same_rows_of(self) -> list[tuple[int, int | None]]:
        res = self.res
        rows = []
        for si, src in enumerate(res.sources):
            same = sorted(src.same, key=lambda t: (self.band_of[res.tracks[t].camera_id], res.tracks[t].first_time, t))
            rows += [(si, t) for t in same] or [(si, None)]
        return rows

    def build_summary(self, tmp: Path) -> None:
        res = self.res
        ws = self.wb.active
        ws.title = SHEET_SUM
        n_th = len(res.thresholds)
        ws["A1"] = "類似スコアレポート（画像ペア単位）"
        ws["A1"].font = Font(bold=True, size=14)
        w_sum = [11, 9, 9, 9, 13, 11, 11, 11]
        for j, w in enumerate(SUM_LEFT_WIDTHS + w_sum * n_th, 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        r = self.write_rows(ws, 3, self.common_info("画像ペア単位（検索元の画像 1 枚 × 検索先の画像 1 枚の組を 1 つずつ。平均値などにまとめない）")
                            + [("画像ペアの数", f"{res.total_image_pairs():,} 組（一覧の行数）")])
        r += 1
        ws.cell(r, 1, "同一人物の追跡IDの画像ペア").font = Font(bold=True, size=12)
        for i, t in enumerate(["順位 = 同じ検索元の他人の画像ペアの中で何位か（同一人物の他の追跡IDの組は数えない。同点は上位）。"
                               "差 = 本人の組の最高 − 他人の画像ペアの最高（全カメラ）。差が負なら他人に負けている（赤）。最良の順位 1 位は緑",
                               "1 位の組数 = 他人の画像ペアの最高以上の本人の組の数。組の 1 つずつの値は「本人の画像ペア」シート。"
                               "出現時間 = " + self.time_note()], r + 1):
            ws.cell(i, 1, t).font = Font(size=10)
        hr = r + 3
        self._group_head(ws, hr, "同一人物の追跡ID", SUM_HEADS)
        r = hr + 2
        r_a = r
        last_col = G0 - 1 + len(SUM_HEADS) * n_th
        prev = None
        for si, t in self.same_rows_of():
            if si != prev:
                r = self.source_head_row(ws, r, si, last_col)
                prev = si
            self.same_cells(ws, r, t)
            for ti in range(n_th):
                st = pair_same_stats(self.views[(si, ti)], [t])[0] if t is not None else None
                vals = None if st is None else [st.n, st.max, st.median, st.min, st.diff, st.best_rank, st.worst_rank, st.n_first]
                for j, fmt in enumerate(["0", "0.000", "0.000", "0.000", "+0.000;-0.000;0.000", "0", "0", "0"]):
                    cell = ws.cell(r, G0 + len(SUM_HEADS) * ti + j)
                    v = None if vals is None else vals[j]
                    if v is None or (isinstance(v, float) and math.isnan(v)):
                        cell.value, cell.alignment = "—", CENTER
                    else:
                        cell.value, cell.number_format = v, fmt
            r += 1
        for ti in range(n_th):
            c0 = G0 + len(SUM_HEADS) * ti
            self._mark(ws, get_column_letter(c0 + 4), r_a, r - 1, bad="<0")
            self._mark(ws, get_column_letter(c0 + 5), r_a, r - 1, good="=1", bad=">1")

        r += 2
        ws.cell(r, 1, "検索元ごとの画像ペア").font = Font(bold=True, size=12)
        hr = r + 1
        self._group_head(ws, hr, "同一人物の追跡ID数", SRC_HEADS, sub=None)
        r = hr + 2
        for si, src in enumerate(res.sources):
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=G0 - 1)
            ws.cell(r, 1, len(src.same) if len(res.sources) == 1 else f"{src.label}: {len(src.same)}").alignment = CENTER
            for ti in range(n_th):
                pv = self.views[(si, ti)]
                oth = np.flatnonzero(~pv.same)
                c0 = G0 + len(SRC_HEADS) * ti
                vals: list = [int(res.block(si, ti).n_src), len(pv), int(pv.same.sum()), len(oth)]
                if len(oth):
                    i = int(oth[np.argmax(pv.sims[oth])])
                    tr = res.tracks[int(pv.track[i])]
                    vals += [float(pv.sims[i]), f"{tr.camera_id} ID{tr.track_id} {res.img_name[pv.tgt_img[i]]}",
                             float(pv.sims[oth].astype(np.float64).mean())]
                else:
                    vals += ["—", "—", "—"]
                for j, v in enumerate(vals):
                    cell = ws.cell(r, c0 + j, v)
                    if isinstance(v, float):
                        cell.number_format = "0.000"
            r += 1
        r = self.source_faces(ws, r + 1, tmp)
        ws.cell(r, 1, "見方・注意").font = Font(bold=True, size=12)
        self.write_rows(ws, r + 1, [
            ("", "類似度 = 検索元の画像 1 枚と検索先の画像 1 枚の特徴量のコサイン類似度。追跡ID単位のレポートの「平均値」は、"
                 "その追跡IDの画像ペアの類似度の平均（同じ算出結果なら同じ値）"),
            *self.common_notes(),
            ("", "「分布図」: 行 = 検索元 × 検索先が映ったカメラ。1 点 = 画像ペア 1 組（赤 = 同一人物として指定した追跡IDの画像、灰 = 他人）"),
            ("", f"「{self.list_name}」（一覧。シート名 = 検索元）は分布図のデータ（グラフが行の位置を参照している）なので、並べ替えないこと（並べ替えるときは別のシートにコピーしてから）"),
            ("", "「図の補助」はグラフの線に使う隠しシート（シート見出しの右クリック →「再表示」で見られる）。"
                 "上位k%平均・代表ベクトルなど、組をまとめたスコアは追跡ID単位のレポートで出す"),
        ])
        ws.freeze_panes = get_column_letter(G0) + "1"

    def _group_head(self, ws, hr: int, second: str, heads: list[str], sub: list[str] | None = LEFT_HEADS) -> None:
        """見出し 2 行: 左（A = 検索元、B〜D = second）と、閾値ごとの heads（E 列から）。"""
        res = self.res
        self.left_head(ws, hr, second, sub)
        for ti, th in enumerate(res.thresholds):
            c0 = G0 + len(heads) * ti
            ws.merge_cells(start_row=hr, start_column=c0, end_row=hr, end_column=c0 + len(heads) - 1)
            _head(ws, hr, c0, f"{res.th_text(th)}の画像")
            for j, h in enumerate(heads):
                _head(ws, hr + 1, c0 + j, h)
        for rr in (hr, hr + 1):
            for c in range(1, G0):
                cell = ws.cell(rr, c)
                cell.font, cell.fill, cell.alignment = Font(bold=True, color="FFFFFFFF"), HEAD_FILL, CENTER
        for c in range(1, G0 + len(heads) * len(res.thresholds)):
            ws.cell(hr, c).fill = HEAD_FILL
        ws.row_dimensions[hr + 1].height = 30

    @staticmethod
    def _mark(ws, col: str, r0: int, r1: int, good: str | None = None, bad: str | None = None) -> None:
        """数のセルにだけ色を付ける（「—」は Excel では数より大きいとみなされるので ISNUMBER で外す）。"""
        if r1 < r0:
            return
        rng, top = f"{col}{r0}:{col}{r1}", f"{col}{r0}"
        if good:
            ws.conditional_formatting.add(rng, FormulaRule(formula=[f"AND(ISNUMBER({top}),{top}{good})"], fill=GOOD_FILL))
        if bad:
            ws.conditional_formatting.add(rng, FormulaRule(formula=[f"AND(ISNUMBER({top}),{top}{bad})"], fill=BAD_FILL))

    # ---- 本人の画像ペア（1 組ずつ） ----
    def build_same(self) -> None:
        res = self.res
        ws = self.wb.create_sheet(SHEET_SAME)
        for j, (h, w) in enumerate(zip(SAME_HEADS, [26, 10, 30, 9, 18, 8, 30, 19, 9, 12, 14]), 1):
            _head(ws, 1, j, h)
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.row_dimensions[1].height = 30
        ws.freeze_panes = "A2"
        r = 2
        for (si, ti), pv in self.views.items():
            sam = np.flatnonzero(pv.same)
            if not len(sam):
                continue
            oth = pv.sims[~pv.same].astype(np.float64)
            ranks = ranks_among_others(pv.sims[sam], oth) if len(oth) else np.ones(len(sam), np.int64)
            oth_max = float(oth.max()) if len(oth) else None
            band = self.track_band[pv.track[sam]]
            order = np.lexsort((-pv.sims[sam], pv.track[sam], self.track_first[pv.track[sam]], band))
            th = res.th_text(res.thresholds[ti])
            for k in order.tolist():
                p = int(sam[k])
                tr = res.tracks[int(pv.track[p])]
                t_img = int(pv.tgt_img[p])
                sim = float(pv.sims[p])
                row = [res.sources[si].label, th, self.src_image(si, pv.src_img[p]), tr.camera_id, tr.video_name, _tid(tr.track_id),
                       str(res.img_name[t_img]), float(self.img_x[t_img]), sim, int(ranks[k]),
                       sim - oth_max if oth_max is not None else "—"]
                for j, v in enumerate(row, 1):
                    ws.cell(r, j, v)
                ws.cell(r, 8).number_format = self.ax.cell_fmt
                ws.cell(r, 9).number_format = "0.0000"
                ws.cell(r, 11).number_format = "+0.0000;-0.0000;0.0000"
                r += 1
        self.n_same_rows = r - 2
        self._mark(ws, "J", 2, r - 1, good="=1", bad=">1")
        self._mark(ws, "K", 2, r - 1, bad="<0")

    def build(self, path: Path) -> None:
        self.build_list()
        self.build_aux()
        self.build_dist()
        self.build_same()
        with tempfile.TemporaryDirectory() as tmp:          # 顔画像は保存時に読まれるので、保存が終わるまで消さない
            self.build_summary(Path(tmp))
            order = [SHEET_SUM, SHEET_SAME, SHEET_DIST, self.list_name, SHEET_AUX]
            self.wb._sheets = [self.wb[n] for n in order]
            _finish_sheets(self.wb, SHEET_SUM, hidden=(SHEET_AUX,))
            path.parent.mkdir(parents=True, exist_ok=True)
            self.wb.save(path)
        _postprocess(path, self.cached, None, streams={self.list_name: self.list_stream})


def write_pair_report(path: Path | str, res: ScoreResult, result_path: str = "") -> dict:
    """算出結果 res を画像ペア単位の Excel に書く。
    戻り値: {"charts": 分布図の数, "list_rows": 一覧の行数（画像ペアの数）, "same_rows": 本人の画像ペアの数}"""
    if not res.has_pairs:
        raise ValueError("この算出結果には画像ペアのデータがありません（以前の版の算出結果）。類似スコア算出で算出し直してください")
    total = res.total_image_pairs()
    if total > MAX_LIST_ROWS:
        raise ValueError(f"画像ペアが {total:,} 組あり、Excel の 1 シート（{MAX_LIST_ROWS:,} 行）に収まりません。"
                         "この検索元は追跡ID単位で出力してください")
    w = _PairWriter(res, result_path)
    w.build(Path(path))
    n_charts = sum(1 for key in res.blocks if res.blocks[key].n_src) * len(w.cams)
    return {"charts": n_charts, "list_rows": w.n_list_rows, "same_rows": w.n_same_rows}
