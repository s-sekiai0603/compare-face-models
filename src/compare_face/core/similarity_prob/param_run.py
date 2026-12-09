r"""類似確率パラメータ算出（確率パラメータ類推フェーズ）の実行（GUI 非依存）。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .beta import BetaParams, default_prior, fit_beta
from .logistic import compare_models, fit_logistic
from .compute import FEATURE_MODEL, LANDMARK_MODEL, embed_tracks
from .ini_io import ProbParams, default_ini_path, write_ini
from .pairs import PairItem, collect_similarities
from .spec import TrackIndex, TrackKey


@dataclass
class ParamResult:
    params: ProbParams
    sims_same: np.ndarray
    sims_diff: np.ndarray
    n_same_pairs: int       # 追跡ID組合せ数
    n_diff_pairs: int
    ini_path: Path
    comparison: dict | None = None      # Beta とロジスティック回帰の比較（compare_models）


def run_param_calc(gallery_dir: Path | str, items: list[PairItem], groups: list[list[TrackKey]], prior: float | None = None,
                   progress=lambda s: None, models=None, index: TrackIndex | None = None) -> ParamResult:
    """組合せ items（同一 / 別人）の画像ペア類似度から同一・別人の Beta 分布とロジスティック回帰（類似度のみ）を推定し、ini を出力する。
    prior が None なら 同一：別人の追跡ID組合せ数比。"""
    n_same = sum(1 for i in items if i.same)
    n_diff = len(items) - n_same
    if n_same == 0 or n_diff == 0:
        raise ValueError("同一人物の組合せと別人の組合せがそれぞれ 1 件以上必要です")
    progress("比較対象フォルダを走査中…")
    index = index or TrackIndex(gallery_dir)
    keys = [k for it in items for k in (it.a, it.b)]
    embs = embed_tracks(index, keys, progress, models)
    sims_same, sims_diff = collect_similarities([i for i in items if i.a in embs and i.b in embs], lambda k: embs[k])
    progress(f"Beta 分布を推定中…（同一 {len(sims_same)} 件 / 別人 {len(sims_diff)} 件）")
    same, diff = fit_beta(sims_same), fit_beta(sims_diff)
    progress("ロジスティック回帰を推定中…")
    logistic = fit_logistic(sims_same, sims_diff)
    comparison = compare_models(sims_same, sims_diff, same, diff, logistic)
    p = default_prior(n_same, n_diff) if prior is None else float(prior)
    params = ProbParams(same, diff, p, FEATURE_MODEL, LANDMARK_MODEL, [list(g) for g in groups], logistic)
    ini = default_ini_path(gallery_dir)
    write_ini(ini, params)
    progress(f"パラメータを出力しました: {ini}")
    return ParamResult(params, sims_same, sims_diff, n_same, n_diff, ini, comparison)
