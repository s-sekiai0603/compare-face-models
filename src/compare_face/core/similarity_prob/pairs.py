r"""追跡ID × 追跡ID の組合せ（同一人物 / 別人）の生成・提案と、画像ペア類似度の収集。"""
from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .spec import TrackIndex, TrackKey

MIN_DIFF_IMAGE_PAIRS = 500   # 別人の画像ペア数の最低目標（Beta 分布の推定に必要なデータ量）


@dataclass
class PairItem:
    a: TrackKey
    b: TrackKey
    same: bool
    n_images: int = 0        # 画像ペア数（a の採用画像数 × b の採用画像数）
    user_added: bool = False

    @property
    def key(self) -> frozenset:
        return frozenset((self.a, self.b))


def image_pairs(index: TrackIndex, a: TrackKey, b: TrackKey) -> int:
    return len(index.entries_of(a)) * len(index.entries_of(b))


def same_pairs(index: TrackIndex, groups: list[list[TrackKey]]) -> list[PairItem]:
    """同一人物グループごとの総当たり（採用画像のある追跡IDのみ）。"""
    out: list[PairItem] = []
    seen: set = set()
    for g in groups:
        ks = [k for k in g if index.entries_of(k)]
        for a, b in combinations(ks, 2):
            p = PairItem(a, b, True, image_pairs(index, a, b))
            if p.key not in seen:
                seen.add(p.key)
                out.append(p)
    return out


def required_diff_image_pairs(n_same_image_pairs: int) -> int:
    """別人側に必要な画像ペア数の目標 = 同一側と同数、ただし最低 MIN_DIFF_IMAGE_PAIRS。"""
    return max(n_same_image_pairs, MIN_DIFF_IMAGE_PAIRS)


def suggest_diff_pairs(index: TrackIndex, groups: list[list[TrackKey]], target: int, seed: int = 0) -> list[PairItem]:
    """別人の組合せを提案する。まず別の同一人物グループ同士（確実に別人）、足りなければグループに入っていない
    追跡IDとの組合せ（同一人物と指定されていない追跡IDは別人とみなす提案。画面で確認・変更する）を、目標の画像ペア数まで足す。"""
    rng = random.Random(seed)
    in_group = {k for g in groups for k in g}
    out: list[PairItem] = []
    total = 0
    seen: set = set()

    def add(a: TrackKey, b: TrackKey) -> bool:
        nonlocal total
        n = image_pairs(index, a, b)
        p = PairItem(a, b, False, n)
        if n == 0 or p.key in seen:
            return False
        seen.add(p.key)
        out.append(p)
        total += n
        return True

    members = [[k for k in g if index.entries_of(k)] for g in groups]
    cross = [(a, b) for gi, gj in combinations(range(len(members)), 2) for a in members[gi] for b in members[gj]]
    rng.shuffle(cross)
    for a, b in cross:
        if total >= target:
            return out
        add(a, b)
    others = sorted(k for k in index.tracks if k not in in_group)
    mem_flat = [k for m in members for k in m]
    cand = [(a, b) for a in mem_flat for b in others]
    rng.shuffle(cand)
    for a, b in cand:
        if total >= target:
            break
        add(a, b)
    return out


def collect_similarities(items: list[PairItem], emb_of) -> tuple[np.ndarray, np.ndarray]:
    """同一 / 別人の画像ペアのコサイン類似度をそれぞれ集める。emb_of(TrackKey) -> (n, d) の L2 正規化済み特徴量。"""
    same, diff = [], []
    for it in items:
        s = (emb_of(it.a) @ emb_of(it.b).T).ravel()
        (same if it.same else diff).append(s)
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.float32)  # noqa: E731
    return cat(same), cat(diff)
