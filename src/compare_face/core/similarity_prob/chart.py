r"""類似確率の統計チャート（matplotlib。画面表示と Excel 貼付 PNG の両方に使う）。"""
from __future__ import annotations

from datetime import datetime

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from .beta import BetaParams, to_unit

_JP_FONTS = ["Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP", "IPAexGothic"]


def _fonts() -> list[str]:
    """インストール済みの日本語フォントだけを優先順に並べる（無いフォント名を並べると警告が大量に出る）。"""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in _JP_FONTS if f in have] + ["sans-serif"]
RED, GRAY, BLUE = "#d62728", "#9a9a9a", "#1f77b4"


def _fig(w: float, h: float) -> Figure:
    return Figure(figsize=(w, h), dpi=100)


def beta_chart(same: BetaParams, diff: BetaParams, sims_same, sims_diff, prior: float | None = None) -> Figure:
    """パラメータ確認用: 同一 / 別人の類似度ヒストグラム + 推定した Beta 分布 + 類似度→確率の曲線。"""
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
            ax2.plot(xs, probability(xs, same, diff, prior), color="#2c7fb8", lw=2)
            ax2.set_ylim(-0.02, 1.02)
            ax2.set_xlabel("コサイン類似度")
            ax2.set_ylabel("同一人物である確率")
            ax2.set_title(f"類似度 → 確率（事前確率 {prior:.3f}）")
            ax2.grid(alpha=0.3)
        fig.tight_layout()
        return fig


def _fmt_time(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%m/%d %H:%M") if t > 1e9 else f"{t:.0f}s"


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
        if gray:
            ax.scatter([xv(r) for r in gray], [r.prob for r in gray], s=22, c=GRAY, alpha=0.8, label=f"比較対象 ({len(gray)})", zorder=2)
        if red:
            ax.scatter([xv(r) for r in red], [r.prob for r in red], s=60, c=RED, marker="o", edgecolors="black",
                       label=f"同一人物として指定 ({len(red)})", zorder=4)
            for i, r in enumerate(sorted(red, key=lambda r: xv(r))):
                dy = 28 + 18 * (i % 3)
                ax.annotate(f"{r.label}\n確率 {r.prob:.3f}", (xv(r), r.prob), xytext=(10, -dy if r.prob > 0.5 else dy),
                            textcoords="offset points", fontsize=7, color=RED, zorder=5,
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, alpha=0.9),
                            arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
        gmax = stats.get("gray_max")
        if gmax is not None:
            ax.axhline(gmax, color="#555555", ls="--", lw=1, zorder=1)
            ax.annotate(f"グレー最高確率 {gmax:.3f}", (1.0, gmax), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                        textcoords="offset points", ha="right", fontsize=8, color="#333333")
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
        ax.text(0.01, 0.99, txt, transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="#888888", alpha=0.9))
        if rows:
            ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        return fig


def save_png(fig: Figure, path) -> None:
    fig.savefig(str(path), dpi=100, facecolor="white")
