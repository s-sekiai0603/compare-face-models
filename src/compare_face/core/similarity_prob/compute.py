r"""類似確率: モデルの読込と追跡IDごとの顔特徴量の計算（顔サイズ別精度検証と同じ方法）。"""
from __future__ import annotations

import numpy as np

from ..features import get_extractor
from ..landmarks import get_aligner
from ..report.cache import EmbeddingCache
from ..report.pipeline import _stats_note, embed_entries
from .spec import TrackIndex, TrackKey

FEATURE_MODEL = "CVLFace KP-RPE ViT-B (WebFace12M)"
LANDMARK_MODEL = "RetinaFace-R50 (Pytorch_Retinaface)"


def load_models(progress=lambda s: None, feature: str = FEATURE_MODEL, landmark: str = LANDMARK_MODEL):
    progress(f"モデルを読み込み中…（特徴量: {feature} / ランドマーク: {landmark}）")
    extractor = get_extractor(feature)
    aligner = get_aligner(landmark)
    for obj in (extractor, aligner):
        if not obj.weights_ready():
            obj.download_weights(log=progress)
    extractor.load()
    aligner.load()
    return extractor, aligner


def embed_tracks(index: TrackIndex, keys, progress=lambda s: None, models=None,
                 feature: str = FEATURE_MODEL, landmark: str = LANDMARK_MODEL) -> dict[TrackKey, np.ndarray]:
    """指定した追跡IDの採用画像の特徴量（L2 正規化済み）を計算する。特徴量は比較対象フォルダの .embedding_cache を使う。"""
    keys = list(dict.fromkeys(keys))
    entries = [e for k in keys for e in index.entries_of(k)]
    if not entries:
        return {}
    extractor, aligner = models or load_models(progress, feature, landmark)
    cache = EmbeddingCache(index.root, feature, landmark)
    cache.load()
    emb, stats = embed_entries(extractor, aligner, entries,
                               lambda i, n: progress(f"顔特徴量を計算中… ({i}/{n})"), cache)
    cache.save()
    progress(f"顔特徴量: {len(entries)} 枚 / {_stats_note(stats, extractor.needs_landmarks)} "
             f"/ キャッシュ再利用 {cache.hits} 件・新規 {cache.misses} 件")
    out: dict[TrackKey, np.ndarray] = {}
    pos = 0
    for k in keys:
        n = len(index.entries_of(k))
        if n:
            out[k] = emb[pos:pos + n]
        pos += n
    return out
