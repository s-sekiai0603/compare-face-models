r"""Beta 分布による同一人物 / 別人の類似度モデルと、尤度比・確率の計算。

類似度（コサイン類似度 s ∈ [-1, 1]）を x = (s + 1) / 2 ∈ (0, 1) に写して Beta 分布をあてはめる。
尤度比 LR = f_同一(x) / f_別人(x)、確率 P = LR·π / (LR·π + (1 − π))（π = 事前確率）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EPS = 1e-4
MIN_SAMPLES = 5


def to_unit(s):
    """コサイン類似度 → (0, 1)。"""
    return np.clip((np.asarray(s, np.float64) + 1.0) / 2.0, EPS, 1.0 - EPS)


@dataclass
class BetaParams:
    alpha: float
    beta: float
    n: int = 0          # 推定に使った類似度の数（画像ペア数）
    mean: float = 0.0   # 類似度（コサイン）の平均
    std: float = 0.0    # 類似度（コサイン）の標準偏差

    def logpdf(self, x):
        from scipy.stats import beta as _beta
        return _beta.logpdf(x, self.alpha, self.beta)

    def pdf(self, x):
        from scipy.stats import beta as _beta
        return _beta.pdf(x, self.alpha, self.beta)


def fit_beta(sims) -> BetaParams:
    """コサイン類似度の配列から Beta(α, β) を最尤推定する（失敗時はモーメント法）。"""
    s = np.asarray(sims, np.float64).ravel()
    s = s[np.isfinite(s)]
    if len(s) < MIN_SAMPLES:
        raise ValueError(f"類似度の数が少なすぎます（{len(s)} 件。{MIN_SAMPLES} 件以上必要）")
    x = to_unit(s)
    m, v = float(x.mean()), float(x.var())
    v = max(v, 1e-6)
    common = m * (1 - m) / v - 1                      # モーメント法
    a0, b0 = max(m * common, 0.1), max((1 - m) * common, 0.1)
    a, b = a0, b0
    try:
        from scipy.stats import beta as _beta
        fa, fb, _, _ = _beta.fit(x, a0, b0, floc=0, fscale=1)
        if np.isfinite(fa) and np.isfinite(fb) and fa > 0 and fb > 0:
            a, b = float(fa), float(fb)
    except Exception:  # noqa: BLE001
        pass
    return BetaParams(a, b, len(s), float(s.mean()), float(s.std()))


def log_likelihood_ratio(sim, same: BetaParams, diff: BetaParams):
    x = to_unit(sim)
    return same.logpdf(x) - diff.logpdf(x)


def low_sim_floor(same: BetaParams, diff: BetaParams) -> float:
    """尤度比が最小になる類似度（別人の平均より低い側〜同一人物の平均の間）。
    別人の Beta は左の裾が細いので、これより低い類似度では尤度比が再び上がって「同一人物」の確率が戻ってしまう。
    そのため確率の計算ではこれより低い類似度をこの値とみなす（類似度が低いほど確率が下がる単調な形にする）。"""
    hi = max(same.mean, diff.mean)
    grid = np.linspace(-1.0, hi, 2001)
    return float(grid[int(np.argmin(log_likelihood_ratio(grid, same, diff)))])


def probability(sim, same: BetaParams, diff: BetaParams, prior: float):
    """類似度 sim（スカラー or 配列）から同一人物である確率を返す。
    尤度比が最小になる類似度（low_sim_floor）より低い類似度は、その値の確率にそろえる。"""
    prior = min(max(float(prior), 1e-6), 1 - 1e-6)
    sim = np.maximum(np.asarray(sim, np.float64), low_sim_floor(same, diff))
    z = log_likelihood_ratio(sim, same, diff) + math.log(prior / (1 - prior))
    z = np.clip(z, -700, 700)
    return 1.0 / (1.0 + np.exp(-z))


def default_prior(n_same_pairs: int, n_diff_pairs: int) -> float:
    """同一：別人の組合せ数比から事前確率（同一 / 全体）。"""
    tot = n_same_pairs + n_diff_pairs
    return n_same_pairs / tot if tot > 0 else 0.5
