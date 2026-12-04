r"""類似スコア算出画面のプレビュー（matplotlib）と、同一人物の追跡IDの順位の表。Excel の分布図と同じ点・線を描く。"""
from __future__ import annotations

from datetime import datetime

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from ..similarity_prob.chart import _fonts
from .result import ScoreResult
from .scores import METHODS, others_mask, rank_among_others

CAM_FILLS = ["#E4DFEC", "#FCE4D6", "#E2EFDA", "#DDEBF7", "#FFF2CC", "#EDEDED", "#D9E1F2", "#F8CBAD"]
RED, GRAY, INK = "#E34948", "#A5A5A5", "#0B0B0B"
MARKERS = ["o", "D", "^", "s", "x", "*"]


def preview_figure(res: ScoreResult, si: int, ti: int, method: str, k: float) -> Figure:
    """検索元 si・閾値 ti・方法 method の分布図（段 = カメラ。横 = 登場時刻、縦 = スコア）。"""
    import matplotlib.dates as mdates
    cams = res.camera_order()
    blk = res.block(si, ti)
    src = res.sources[si]
    same = res.same_set(si)
    th = res.thresholds[ti]
    with rc_context({"font.family": _fonts(), "axes.unicode_minus": False}):
        fig = Figure(figsize=(10, 1.55 * max(1, len(cams)) + 0.8), dpi=100)
        if blk.n_src == 0 or len(blk.targets) == 0:
            ax = fig.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, f"検索元に {th:g}px を超える画像が無いので比べられない" if blk.n_src == 0
                    else f"{th:g}px を超える画像のある検索先（検索元の追跡ID以外）が無い", ha="center", va="center")
            ax.set_axis_off()
            return fig
        vals = blk.values(method, k)
        absolute = all(t > 1e9 for t in blk.times) if len(blk.times) else False
        xv = (lambda s: mdates.date2num(datetime.fromtimestamp(s))) if absolute else (lambda s: s / 3600)
        cam_of = np.array([res.tracks[int(t)].camera_id for t in blk.targets])
        oth = others_mask(blk, same)
        axes = fig.subplots(len(cams), 1, sharex=True, squeeze=False)[:, 0]
        for b, (ax, cam) in enumerate(zip(axes, cams)):
            ax.set_facecolor(CAM_FILLS[b % len(CAM_FILLS)])
            m = (cam_of == cam) & oth
            if m.any():
                xs = [xv(t) for t in blk.times[m]]
                ax.scatter(xs, vals[m], s=6, c=GRAY, zorder=2)
                j = int(np.argmax(vals[m]))
                mx, mean = float(vals[m][j]), float(vals[m].mean())
                ax.axhline(mx, color="#52514E", ls="--", lw=0.8, zorder=1)
                ax.axhline(mean, color="#52514E", ls=":", lw=0.8, zorder=1)
                ax.scatter([xs[j]], [mx], s=40, facecolors="none", edgecolors=INK, zorder=4)
                tid = res.tracks[int(blk.targets[m][j])].track_id
                ax.annotate(f"他人の最高 ID{tid}", (xs[j], mx), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7)
            if src.track is not None and src.camera_id == cam and src.time is not None:
                ax.axvline(xv(src.time), color=RED, ls="--", lw=1, zorder=1)
            # 記号は検索元自身も数えた時刻の順（Excel と同じ。どの検索元でも同じ追跡IDは同じ記号）
            members = same | ({src.track} if src.track is not None else set())
            mine = sorted([t for t in members if res.tracks[t].camera_id == cam], key=lambda t: (res.tracks[t].first_time, t))
            local = {int(t): i for i, t in enumerate(blk.targets)}
            for n, t in enumerate(mine):
                i = local.get(t)
                if i is not None and t != src.track:
                    ax.scatter([xv(blk.times[i])], [vals[i]], s=45, c=RED, marker=MARKERS[n % len(MARKERS)], edgecolors="white", zorder=5)
                    ax.annotate(f"ID{res.tracks[t].track_id}", (xv(blk.times[i]), vals[i]), xytext=(6, -3), textcoords="offset points",
                                fontsize=7, color=RED)
            ax.set_ylim(min(-0.25, float(np.floor(vals.min() * 4) / 4)), 1.0)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_ylabel(cam, rotation=0, ha="right", va="center", fontsize=9)
            ax.grid(alpha=0.4, color="white")
            ax.tick_params(labelsize=7)
        if absolute:
            axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        else:
            axes[-1].set_xlabel("映像内経過（時間）")
        label = METHODS[method].replace("k%", f"{k:g}%")
        fig.suptitle(f"{label}　検索元: {src.label}　{th:g}px < 画像（総追跡ID数 {res.counts.get(f'{th:g}', {}).get('tracks', 0):,}）",
                     fontsize=10)
        fig.tight_layout()
        return fig


def same_rank_rows(res: ScoreResult, si: int, ti: int, k: float) -> list[tuple[str, dict[str, tuple[float, int, float] | None]]]:
    """同一人物の追跡IDごとに、方法 → (スコア, 他人の中の順位, 他人の最高との差)。その閾値で画像が無ければ None。"""
    blk = res.block(si, ti)
    same = res.same_set(si)
    oth = others_mask(blk, same)
    vals = {m: blk.values(m, k) for m in METHODS} if len(blk.targets) else {}
    local = {int(t): i for i, t in enumerate(blk.targets)}
    out = []
    band = {c: i for i, c in enumerate(res.camera_order())}     # Excel のサマリと同じ並び（カメラIDの大きい順 → 時刻）
    for t in sorted(same, key=lambda t: (band[res.tracks[t].camera_id], res.tracks[t].first_time, t)):
        tr = res.tracks[t]
        row = {}
        for m in METHODS:
            i = local.get(t)
            if i is None or not oth.any():
                row[m] = None if i is None else (float(vals[m][i]), 1, float("nan"))
                continue
            own = float(vals[m][i])
            row[m] = (own, rank_among_others(own, vals[m][oth]), own - float(vals[m][oth].max()))
        out.append((f"{tr.camera_id} ID{tr.track_id}", row))
    return out
