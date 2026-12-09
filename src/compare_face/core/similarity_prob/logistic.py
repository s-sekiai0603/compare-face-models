r"""ロジスティック回帰による同一人物 / 別人の類似度モデル（Beta 尤度比との比較用）。

入力は類似度（コサイン類似度 s）だけ。logit P = w·s + b を、同一 / 別人の画像ペアの類似度から最尤推定する（切片は罰則なし、
w に弱い L2 罰則: 完全に分離できるデータでも発散しないようにするため）。

b には学習データの同一 : 別人の比（π_train）が混ざっているので、確率を出すときは切片を事前確率 π に付け替える:
    logit P = w·s + b − logit(π_train) + logit(π)
π_train は学習に使った画像ペアの 同一 /（同一 + 別人）。クラス重みは付けない（付けると π_train = 0.5 の扱いになる）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

L2 = 1e-4
MIN_SAMPLES = 5


@dataclass
class LogisticParams:
    w: float
    b: float
    n_same: int = 0     # 学習に使った同一の画像ペア数
    n_diff: int = 0     # 学習に使った別人の画像ペア数

    @property
    def prior_train(self) -> float:
        """学習データの事前確率（同一 / 全体）。"""
        tot = self.n_same + self.n_diff
        return self.n_same / tot if tot > 0 else 0.5


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def fit_logistic(sims_same, sims_diff, l2: float = L2) -> LogisticParams:
    """同一 / 別人の画像ペアのコサイン類似度から w, b を推定する（ニュートン法）。"""
    ss = np.asarray(sims_same, np.float64).ravel()
    sd = np.asarray(sims_diff, np.float64).ravel()
    ss, sd = ss[np.isfinite(ss)], sd[np.isfinite(sd)]
    if len(ss) < MIN_SAMPLES or len(sd) < MIN_SAMPLES:
        raise ValueError(f"類似度の数が少なすぎます（同一 {len(ss)} 件 / 別人 {len(sd)} 件。それぞれ {MIN_SAMPLES} 件以上必要）")
    x = np.concatenate([ss, sd])
    y = np.concatenate([np.ones(len(ss)), np.zeros(len(sd))])
    theta = np.array([0.0, _logit(len(ss) / len(x))])        # [w, b]。b は 0 件目の事前確率から始める
    pen = np.array([l2, 0.0])
    X = np.stack([x, np.ones_like(x)], axis=1)

    def loss(t) -> float:
        z = X @ t
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(pen * t * t))

    cur = loss(theta)
    for _ in range(100):
        p = _sigmoid(X @ theta)
        grad = X.T @ (p - y) + pen * theta
        hess = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen) + 1e-12 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while t > 1e-8:                                   # 損失が下がるまで刻みを半分にする
            new = theta - t * step
            nl = loss(new)
            if nl <= cur + 1e-12:
                break
            t /= 2
        else:
            break
        theta, done = new, abs(cur - nl) < 1e-10 * max(1.0, abs(cur))
        cur = nl
        if done:
            break
    if not np.all(np.isfinite(theta)):
        raise ValueError("ロジスティック回帰の推定に失敗しました")
    return LogisticParams(float(theta[0]), float(theta[1]), len(ss), len(sd))


def probability(sim, params: LogisticParams, prior: float):
    """類似度 sim（スカラー or 配列）から同一人物である確率を返す。切片を学習時の事前確率から prior に付け替える。"""
    z = params.w * np.asarray(sim, np.float64) + params.b - _logit(params.prior_train) + _logit(prior)
    return _sigmoid(z)


def compare_models(sims_same, sims_diff, same, diff, logistic: LogisticParams) -> dict[str, dict[str, float]]:
    """Beta 尤度比とロジスティック回帰を、学習に使った画像ペアで比べる（事前確率は学習データの比。どちらも学習データでの値なので参考）。
    戻り値: {"beta" / "logistic": {"log_loss", "brier", "auc"}}。log_loss・brier は小さいほど、auc は大きいほどよい。"""
    from scipy.stats import rankdata

    from . import beta as _beta
    ss = np.asarray(sims_same, np.float64).ravel()
    sd = np.asarray(sims_diff, np.float64).ravel()
    s = np.concatenate([ss, sd])
    y = np.concatenate([np.ones(len(ss)), np.zeros(len(sd))])
    pi = logistic.prior_train
    out = {}
    for name, p in (("beta", _beta.probability(s, same, diff, pi)), ("logistic", probability(s, logistic, pi))):
        pc = np.clip(p, 1e-12, 1 - 1e-12)
        r = rankdata(p)
        auc = (r[y == 1].sum() - len(ss) * (len(ss) + 1) / 2) / (len(ss) * len(sd))
        out[name] = {"log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
                     "brier": float(np.mean((p - y) ** 2)), "auc": float(auc)}
    return out
