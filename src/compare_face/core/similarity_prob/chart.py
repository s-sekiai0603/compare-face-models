r"""類似確率の統計チャート（matplotlib。画面表示と Excel 貼付 PNG の両方に使う）。"""
from __future__ import annotations

from datetime import datetime

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from .beta import BetaParams, to_unit
from .logistic import LogisticParams

_JP_FONTS = ["Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP", "IPAexGothic"]


def _fonts() -> list[str]:
    """インストール済みの日本語フォントだけを優先順に並べる（無いフォント名を並べると警告が大量に出る）。"""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in _JP_FONTS if f in have] + ["sans-serif"]
RED, GRAY, BLUE = "#d62728", "#9a9a9a", "#1f77b4"


def _fig(w: float, h: float) -> Figure:
    return Figure(figsize=(w, h), dpi=100)


class ChartProbe:
    """beta_chart の上下 2 段のグラフに、指定したコサイン類似度の縦線と、その値での確率密度・確率を出す。"""

    def __init__(self, ax1, ax2, same: BetaParams, diff: BetaParams, prior: float | None, logistic: LogisticParams | None = None):
        self.ax1, self.ax2, self.same, self.diff, self.prior, self.logistic = ax1, ax2, same, diff, prior, logistic
        self._artists: list = []

    def show(self, sim: float) -> None:
        from .beta import probability
        for a in self._artists:
            a.remove()
        self._artists.clear()
        sim = float(min(max(sim, -1.0), 1.0))
        u = to_unit(sim)
        lines = [f"コサイン類似度 {sim:.3f}",
                 f"同一人物の確率密度 {float(self.same.pdf(u)) / 2.0:.3f}",    # 変数変換 s=2x-1 → 密度は 1/2（グラフと同じ）
                 f"別人の確率密度 {float(self.diff.pdf(u)) / 2.0:.3f}"]
        for ax in (self.ax1, self.ax2):
            if ax is not None:
                self._artists.append(ax.axvline(sim, color="black", lw=1.2, ls="--", zorder=6))
        if self.prior is not None:
            lines.append(f"同一人物の確率(Beta) {float(probability(sim, self.same, self.diff, self.prior)):.3f}")
            if self.logistic is not None:
                from .logistic import probability as lg_probability
                lines.append(f"同一人物の確率(ロジスティック) {float(lg_probability(sim, self.logistic, self.prior)):.3f}")
        # 縦線が右半分にあるときは枠を左上、左半分にあるときは右上に出して、線と重ならないようにする
        left = sim > 0
        self._artists.append(self.ax1.text(0.02 if left else 0.98, 0.97, "\n".join(lines), transform=self.ax1.transAxes,
                                           ha="left" if left else "right", va="top", fontsize=9, zorder=7, fontfamily=_fonts(),
                                           bbox=dict(boxstyle="round", fc="white", ec="#555555", alpha=0.95)))


def beta_chart(same: BetaParams, diff: BetaParams, sims_same, sims_diff, prior: float | None = None,
               logistic: LogisticParams | None = None) -> Figure:
    """パラメータ確認用: 同一 / 別人の類似度ヒストグラム + 推定した Beta 分布 + 類似度→確率の曲線。
    logistic があれば、類似度→確率の曲線にロジスティック回帰の曲線を重ねて Beta と比べられるようにする。"""
    with rc_context({"font.family": _fonts(), "axes.unicode_minus": False}):
        fig = _fig(8.5, 6.2)
        ax1 = fig.add_subplot(2, 1, 1)
        ax2 = fig.add_subplot(2, 1, 2)
        xs = np.linspace(-1, 1, 401)
        u = to_unit(xs)
        for sims, p, col, name in ((sims_same, same, RED, "同一人物"), (sims_diff, diff, BLUE, "別人")):
            s = np.asarray(sims, np.float64)
            if len(s):
                ax1.hist(s, bins=40, range=(-1, 1), density=True, alpha=0.35, color=col, label=f"{name} 実測 (n={len(s)})")
            ax1.plot(xs, p.pdf(u) / 2.0, color=col, lw=2, label=f"{name} Beta(α={p.alpha:.2f}, β={p.beta:.2f})")  # 変数変換 s=2x-1 → 密度は 1/2
        ax1.set_xlabel("コサイン類似度")
        ax1.set_ylabel("確率密度")
        ax1.set_title("類似度の分布と Beta 分布")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)
        if prior is not None:
            from .beta import probability
            ax2.plot(xs, probability(xs, same, diff, prior), color="#2c7fb8", lw=2, label="Beta 尤度比")
            if logistic is not None:
                from .logistic import probability as lg_probability
                ax2.plot(xs, lg_probability(xs, logistic, prior), color="#e67e22", lw=2, ls="--", label="ロジスティック回帰")
                ax2.legend(fontsize=8, loc="center left")
            ax2.set_ylim(-0.02, 1.02)
            ax2.set_xlabel("コサイン類似度")
            ax2.set_ylabel("同一人物である確率")
            ax2.set_title(f"類似度 → 確率（事前確率 {prior:.3f}）")
            ax2.grid(alpha=0.3)
        fig.tight_layout(h_pad=3.0)
        fig.probe = ChartProbe(ax1, ax2 if prior is not None else None, same, diff, prior, logistic)   # クリックで縦線と値を出す（FigureView が呼ぶ）
        return fig


def _fmt_time(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%m/%d %H:%M") if t > 1e9 else f"{t:.0f}s"


def _place_labels(fig: Figure, ax, labels: list, points: list, fixed: list) -> None:
    """赤ポイントの吹き出しを、互いに・点・統計枠/凡例・軸の外と重ならない位置に置く（候補位置から重なりが最小のものを順に選ぶ）。
    labels = [(x, y, 文字)]、points = 全ポイントの (x, y)、fixed = 避ける要素（Artist）。tight_layout の後に呼ぶ。"""
    if not labels:
        return
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.array(points, dtype=np.float64))      # 全ポイントの画面座標(px)
    axbox = ax.get_window_extent(rend)

    def rect(bb, pad=3.0):
        return (bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)

    def overlap(a, b) -> float:
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        return w * h if w > 0 and h > 0 else 0.0

    occupied = [rect(a.get_window_extent(rend)) for a in fixed]
    for p in pts:                                                           # 点そのもの（半径 ~6px）も避ける
        occupied.append((p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6))
    dirs = [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
    for x, y, text in labels:
        ann = ax.annotate(text, (x, y), xytext=(0, 0), textcoords="offset pixels", ha="center", va="center", fontsize=7,
                          color=RED, zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, alpha=0.95),
                          arrowprops=dict(arrowstyle="-", color=RED, lw=0.8, shrinkA=0, shrinkB=3))
        bb = ann.get_window_extent(rend)
        w, h = bb.width, bb.height
        px, py = ax.transData.transform((x, y))
        best, best_cost = (30.0, 30.0), None
        for r_px in (28, 45, 65, 90, 120, 160, 210):
            for dx, dy in dirs:
                cx, cy = px + dx * r_px, py + dy * r_px
                box = (cx - w / 2 - 3, cy - h / 2 - 3, cx + w / 2 + 3, cy + h / 2 + 3)
                cost = sum(overlap(box, o) for o in occupied) * 10.0 + r_px * 0.5
                out = max(axbox.x0 - box[0], 0) + max(box[2] - axbox.x1, 0) + max(axbox.y0 - box[1], 0) + max(box[3] - axbox.y1, 0)
                cost += out * 200.0                                         # 軸の外にはみ出さない
                if best_cost is None or cost < best_cost:
                    best, best_cost = (cx - px, cy - py), cost
            if best_cost is not None and best_cost < 1.0 + r_px * 0.5 + 1e-6:
                break                                                       # 重なり無しの近い位置が見つかった
        ann.xyann = best
        cx, cy = px + best[0], py + best[1]
        occupied.append((cx - w / 2 - 3, cy - h / 2 - 3, cx + w / 2 + 3, cy + h / 2 + 3))


def probability_chart(title: str, rows: list, stats: dict, source_label: str = "") -> Figure:
    """比較元に対する各追跡IDの確率の散布図。rows は ReportRow（first_time, prob, is_same, label）。
    横軸 = 追跡IDが登場した時間、縦軸 = 確率。グレー = 比較対象、赤 = 同一人物として指定された追跡ID。"""
    import matplotlib.dates as mdates
    with rc_context({"font.family": _fonts(), "axes.unicode_minus": False}):
        fig = _fig(11, 6)
        ax = fig.add_subplot(1, 1, 1)
        use_date = bool(rows) and all(r.first_time > 1e9 for r in rows)
        xv = lambda r: mdates.date2num(datetime.fromtimestamp(r.first_time)) if use_date else r.first_time  # noqa: E731
        gray = [r for r in rows if not r.is_same]
        red = [r for r in rows if r.is_same]
        fixed: list = []          # 吹き出しが避ける、動かない要素（統計枠・凡例・グレー最高確率の注記）
        if gray:
            ax.scatter([xv(r) for r in gray], [r.prob for r in gray], s=22, c=GRAY, alpha=0.8, label=f"比較対象 ({len(gray)})", zorder=2)
        if red:
            ax.scatter([xv(r) for r in red], [r.prob for r in red], s=60, c=RED, marker="o", edgecolors="black",
                       label=f"同一人物として指定 ({len(red)})", zorder=4)
        gmax = stats.get("gray_max")
        if gmax is not None:
            ax.axhline(gmax, color="#555555", ls="--", lw=1, zorder=1)
            fixed.append(ax.annotate(f"グレー最高確率 {gmax:.3f}", (1.0, gmax), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                        textcoords="offset points", ha="right", fontsize=8, color="#333333"))
        if use_date:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d\n%H:%M"))
            ax.set_xlabel("追跡IDの登場時間")
        else:
            ax.set_xlabel("追跡IDの登場時間（映像内経過秒）")
        ax.set_ylabel("同一人物である確率")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3)
        ax.set_title(title + (f"　比較元: {source_label}" if source_label else ""), fontsize=11)
        txt = "\n".join(f"{k} {stats[key]:.3f}" for k, key in (("最高", "max"), ("最低", "min"), ("平均", "mean"), ("中央値", "median"))
                        if stats.get(key) is not None) + f"\n件数 {len(rows)}"
        fixed.append(ax.text(0.01, 0.99, txt, transform=ax.transAxes, va="top", fontsize=9,
                             bbox=dict(boxstyle="round", fc="white", ec="#888888", alpha=0.9)))
        if rows:
            fixed.append(ax.legend(loc="upper right", fontsize=8))
        fig.tight_layout()
        _place_labels(fig, ax, [(xv(r), r.prob, f"{r.label}\n確率 {r.prob:.3f}")
                                for r in sorted(red, key=lambda r: xv(r))],
                      [(xv(r), r.prob) for r in rows], fixed)
        return fig


def save_png(fig: Figure, path) -> None:
    fig.savefig(str(path), dpi=100, facecolor="white")
