r"""類似スコアの計算（GUI・ファイル非依存）。

検索元（追跡IDの画像 N 枚、または顔画像 1 枚）と検索先の追跡ID（画像 M 枚）の N×M 組のコサイン類似度を、方法ごとに 1 つの値にまとめる。
  最大値     : N×M 組の最大（参考。以前の分布図の値）
  平均値     : N×M 組の平均
  中央値     : N×M 組の中央値
  上位k%平均 : 類似度の高い順に上位 k% の組（切り上げ、最低 1 組）の平均。k = 100 なら平均値、k が小さいほど最大値に近い
  代表ベクトル: 検索元・検索先それぞれの画像を時刻順に merge_sec 秒ずつまとめて特徴量を平均（L2 正規化）した代表ベクトルどうしの
               類似度の最大。まとめ方は D:\tools\verify_appearnce_reid（外見識別）の core/merge.py と同じ（assign_groups_rolling）。
顔の高さの閾値（THRESHOLDS）は、検索元・同一人物・他人の画像のすべてに同じく当てる（閾値を「超える」画像だけを使う）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..report.merge import merge_embeddings

THRESHOLDS = (20.0, 40.0, 60.0)
DEFAULT_TOPK_PCT = 75.0
DEFAULT_MERGE_SEC = 1.5
METHODS = {"max": "最大値", "mean": "平均値", "median": "中央値", "topk": "上位k%平均", "rep": "代表ベクトル"}
CHART_METHODS = ("mean", "median", "topk", "rep")      # 分布図を出す方法（最大値は比較用に一覧・サマリだけ）


def topk_count(n_pairs: int, k_pct: float) -> int:
    """上位 k% の組の数（切り上げ。1 以上 n_pairs 以下）。Excel の数式
    MIN(n, MAX(1, ROUNDUP(ROUND(n*k/100, 9), 0))) と同じ値になるようにする（9 桁で丸めてから切り上げ = 浮動小数の誤差で 1 増えない）。"""
    if n_pairs <= 0:
        return 0
    return min(int(n_pairs), max(1, math.ceil(round(n_pairs * float(k_pct) / 100.0, 9))))


def assign_groups_rolling(times: list[float], unit_sec: float) -> list[int]:
    """時刻(秒)の早い順に unit_sec 秒ずつのグループに分ける（D:\\tools\\verify_appearnce_reid の core/merge.py の assign_groups と同じ）。

    先頭の画像を起点に [起点, 起点+unit) を 1 グループとし、次のグループの起点はその区間を過ぎた次の画像の時刻にする
    （固定の格子ではなく画像ごとに再設定）。グループIDは 1 から連番。戻り値は入力と同じ順序の、各画像のグループID。
    compare_face の report/merge.py の assign_groups（先頭から固定の格子）とは区切り方が違うので混ぜないこと。"""
    if not times:
        return []
    if unit_sec <= 0:
        raise ValueError("マージ単位秒数は 0 より大きい値を指定してください")
    ids = [0] * len(times)
    gid, end = 0, None
    for i in sorted(range(len(times)), key=lambda k: times[k]):
        if end is None or times[i] >= end:
            gid += 1
            end = times[i] + unit_sec
        ids[i] = gid
    return ids


def rep_vectors(emb: np.ndarray, times, unit_sec: float) -> np.ndarray:
    """代表ベクトル（merge_sec 秒ずつまとめて平均し L2 正規化）。行 = グループ。"""
    if len(emb) == 0:
        return np.zeros((0, emb.shape[1] if emb.ndim == 2 else 0), np.float32)
    return merge_embeddings(np.asarray(emb, np.float32), assign_groups_rolling([float(t) for t in times], unit_sec))


@dataclass
class Block:
    """検索元 1 つ × 閾値 1 つぶんのスコア。targets の順に並ぶ（追跡IDの番号順）。"""
    n_src: int = 0                     # 検索元の画像数（閾値を超えるもの）
    n_src_rep: int = 0                 # 検索元の代表ベクトルの数
    targets: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))      # 検索先の追跡IDの番号（ScoreResult.tracks の添字）
    times: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))      # 検索先の追跡IDの登場時刻（閾値を超える画像の最早。秒）
    n_tgt: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))        # 検索先の画像数
    n_tgt_rep: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))    # 検索先の代表ベクトルの数
    max: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    mean: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    median: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    rep: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    sorted_sims: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # 検索先ごとの組の類似度（高い順）を連結
    offsets: np.ndarray = field(default_factory=lambda: np.zeros(1, np.int64))       # 検索先 i の組 = sorted_sims[offsets[i]:offsets[i+1]]

    @property
    def n_pairs(self) -> np.ndarray:
        return np.diff(self.offsets)

    def pair_sims(self, i: int) -> np.ndarray:
        return self.sorted_sims[self.offsets[i]:self.offsets[i + 1]]

    def cumsums(self) -> np.ndarray:
        """検索先ごとの累積和（高い順に足したもの。float64）を連結したもの。Excel の上位k%平均の数式が参照する値。"""
        out = np.zeros(len(self.sorted_sims), np.float64)
        for i in range(len(self.targets)):
            a, b = self.offsets[i], self.offsets[i + 1]
            out[a:b] = np.cumsum(self.sorted_sims[a:b].astype(np.float64))
        return out

    def topk(self, k_pct: float) -> np.ndarray:
        """上位 k% 平均（Excel の数式と同じく累積和から求める）。"""
        cs = self.cumsums()
        out = np.zeros(len(self.targets), np.float64)
        for i in range(len(self.targets)):
            n = topk_count(int(self.offsets[i + 1] - self.offsets[i]), k_pct)
            out[i] = cs[self.offsets[i] + n - 1] / n
        return out

    def values(self, method: str, k_pct: float) -> np.ndarray:
        return self.topk(k_pct) if method == "topk" else getattr(self, method)


def compute_block(src_emb: np.ndarray, src_times, gal_emb: np.ndarray, gal_track: np.ndarray, gal_times: np.ndarray,
                  merge_sec: float, exclude_track: int | None = None, exclude_image: int | None = None) -> Block:
    """検索元の画像（src_emb: (N, d)・src_times）と比較対象の画像（gal_emb: (G, d)。gal_track = 画像ごとの追跡IDの番号で、
    同じ追跡IDが連続して並ぶこと。gal_times = 画像ごとの時刻）から、追跡IDごとのスコアを出す。特徴量は L2 正規化済み。
    exclude_track = 検索先に入れない追跡ID（検索元自身）。exclude_image = 組に入れない比較対象の画像（検索元の画像そのもの）。"""
    n = len(src_emb)
    if n == 0 or len(gal_emb) == 0:
        return Block(n_src=n)
    keep = np.ones(len(gal_emb), bool)
    if exclude_image is not None:
        keep[exclude_image] = False
    if exclude_track is not None:
        keep &= gal_track != exclude_track
    gal_emb, gal_track, gal_times = gal_emb[keep], gal_track[keep], gal_times[keep]
    if len(gal_emb) == 0:
        return Block(n_src=n)
    if np.any(np.diff(gal_track) < 0):
        raise ValueError("比較対象の画像は追跡IDの番号順に並べてください")
    sim = (np.asarray(src_emb, np.float32) @ np.asarray(gal_emb, np.float32).T)
    src_rep = rep_vectors(src_emb, src_times, merge_sec)
    tracks, starts = np.unique(gal_track, return_index=True)
    ends = np.append(starts[1:], len(gal_track))
    k = len(tracks)
    blk = Block(n_src=n, n_src_rep=len(src_rep), targets=tracks.astype(np.int32), times=np.zeros(k), n_tgt=np.zeros(k, np.int32),
                n_tgt_rep=np.zeros(k, np.int32), max=np.zeros(k), mean=np.zeros(k), median=np.zeros(k), rep=np.zeros(k))
    chunks, offsets = [], [0]
    for i, (a, b) in enumerate(zip(starts, ends)):
        v = sim[:, a:b].ravel()
        desc = -np.sort(-v)
        chunks.append(desc.astype(np.float32))
        offsets.append(offsets[-1] + len(desc))
        blk.times[i] = float(np.min(gal_times[a:b]))
        blk.n_tgt[i] = b - a
        blk.max[i] = float(desc[0])
        blk.mean[i] = float(np.mean(desc, dtype=np.float64))
        blk.median[i] = float(np.median(desc))
        tr = rep_vectors(gal_emb[a:b], gal_times[a:b], merge_sec)
        blk.n_tgt_rep[i] = len(tr)
        blk.rep[i] = float((src_rep @ tr.T).max())
    blk.sorted_sims = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    blk.offsets = np.asarray(offsets, np.int64)
    return blk


def others_mask(blk: Block, same: set[int]) -> np.ndarray:
    """検索先のうち他人（同一人物として指定していない追跡ID）。"""
    return np.array([int(t) not in same for t in blk.targets], bool)


def rank_among_others(own: float, others: np.ndarray) -> int:
    """他人の追跡IDの中で何位か（自分より高い他人の数 + 1。同点は上位。同一人物の他の追跡IDは数えない）。"""
    return 1 + int(np.sum(np.asarray(others) > own))
