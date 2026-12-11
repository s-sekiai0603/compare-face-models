r"""類似スコアの計算（GUI・ファイル非依存）。

検索元（追跡IDの画像 N 枚、または顔画像 1 枚）と検索先の追跡ID（画像 M 枚）の N×M 組のコサイン類似度を、方法ごとに 1 つの値にまとめる。
  最大値     : N×M 組の最大（参考。以前の分布図の値）
  平均値     : N×M 組の平均
  中央値     : N×M 組の中央値
  上位k%平均 : 類似度の高い順に上位 k% の組（切り上げ、最低 1 組）の平均。k = 100 なら平均値、k が小さいほど最大値に近い。
               k は 3 つ（既定 50 / 75 / 90%）で、方法 topk1 / topk2 / topk3 がそれぞれの k の値
  代表ベクトル: 検索元・検索先それぞれの画像を時刻順に merge_sec 秒ずつまとめて特徴量を平均（L2 正規化）した代表ベクトルどうしの
               類似度の最大。まとめ方は D:\tools\verify_appearnce_reid（外見識別）の core/merge.py と同じ（assign_groups_rolling）。
画像ペア単位（pair_view / pair_same_stats）は、N×M 組を 1 つにまとめずに 1 組ずつ扱う（他人と比べるのも他人の画像ペア 1 組ずつ）。
顔の高さの閾値（THRESHOLDS）は、検索元・同一人物・他人の画像のすべてに同じく当てる（閾値「以上」の画像だけを使う。類似確率と同じ
MIN_FACE_HEIGHT = 40px）。以前の算出結果（20 / 40 / 60px を「超える」）は ScoreResult.height_ge = False で区別する。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..report.merge import merge_embeddings
from ..similarity_prob.spec import MIN_FACE_HEIGHT

THRESHOLDS = (float(MIN_FACE_HEIGHT),)
DEFAULT_TOPK_PCTS = (50.0, 75.0, 90.0)                 # 上位k%平均の k（3 つ）
DEFAULT_MERGE_SEC = 1.5
TOPK_METHODS = ("topk1", "topk2", "topk3")              # 上位k%平均（k の 1 つ目・2 つ目・3 つ目）
METHODS = {"max": "最大値", "mean": "平均値", "median": "中央値", "topk1": "上位k1%平均", "topk2": "上位k2%平均",
           "topk3": "上位k3%平均", "rep": "代表ベクトル"}
CHART_METHODS = ("max", "mean", "median") + TOPK_METHODS + ("rep",)   # 分布図を出す方法（シートの並び。最大値が先頭）


def check_topk_pcts(ks) -> tuple[float, ...]:
    """上位k%平均の k（3 つ）を確かめて float のタプルにする。どれも 0 より大きく 100 以下で、互いに違う値。"""
    ks = tuple(float(k) for k in ks)
    if len(ks) != len(TOPK_METHODS):
        raise ValueError(f"上位k%平均の k は {len(TOPK_METHODS)} つ指定してください")
    if not all(0 < k <= 100 for k in ks):
        raise ValueError("上位k%平均の k は 0 より大きく 100 以下にしてください")
    if len(set(ks)) != len(ks):
        raise ValueError("上位k%平均の k は 3 つとも違う値にしてください")
    return ks


def topk_index(method: str) -> int | None:
    """上位k%平均なら k の番号（0〜2）、ほかの方法なら None。"""
    return TOPK_METHODS.index(method) if method in TOPK_METHODS else None


def method_label(method: str, ks) -> str:
    """表示名（上位k%平均は k の値を入れる: "上位50%平均"）。"""
    i = topk_index(method)
    return f"上位{float(ks[i]):g}%平均" if i is not None else METHODS[method]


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
    n_src: int = 0                     # 検索元の画像数（閾値以上のもの）
    n_src_rep: int = 0                 # 検索元の代表ベクトルの数
    targets: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))      # 検索先の追跡IDの番号（ScoreResult.tracks の添字）
    times: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))      # 検索先の追跡IDの登場時刻（閾値以上の画像の最早。秒）
    n_tgt: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))        # 検索先の画像数
    n_tgt_rep: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))    # 検索先の代表ベクトルの数
    max: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    mean: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    median: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    rep: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    sorted_sims: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # 検索先ごとの組の類似度（高い順）を連結
    offsets: np.ndarray = field(default_factory=lambda: np.zeros(1, np.int64))       # 検索先 i の組 = sorted_sims[offsets[i]:offsets[i+1]]
    # 画像ペア単位のデータ（compute_block に src_ids / gal_ids を渡したときだけ。以前の算出結果には無い）
    src_img: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))      # 検索元の画像（画像表の番号。比較対象に無い画像は -1）
    pair_img: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))     # 検索先の画像（画像表の番号。列の順）
    pair_mat: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))  # (検索元の画像, 検索先の画像) の類似度

    @property
    def n_pairs(self) -> np.ndarray:
        return np.diff(self.offsets)

    @property
    def min(self) -> np.ndarray:
        """検索先ごとの N×M 組の類似度の最小（組は高い順に並べてあるので各検索先の最後）。一覧・上位一覧に出す（方法ではない）。"""
        if not len(self.targets):
            return np.zeros(0, np.float64)
        return self.sorted_sims[self.offsets[1:] - 1].astype(np.float64)

    def pair_sims(self, i: int) -> np.ndarray:
        return self.sorted_sims[self.offsets[i]:self.offsets[i + 1]]

    def restrict(self, keep_tracks, img_track: np.ndarray) -> "Block":
        """検索先を keep_tracks（追跡IDの番号）だけにしたブロック。値は元のまま（追跡IDごとのスコアは検索先どうしで影響し合わない）。
        img_track = 画像表の追跡ID（画像ペアの列を絞るのに使う）。類似度の行列は元のまま切り出すので、
        検索先を絞って計算し直したとき（行列の形が変わり float32 の丸めがわずかに変わる）と違い、全追跡IDの値とビット単位で同じ。"""
        keep_tracks = np.asarray(sorted(keep_tracks), np.int32)
        idx = np.flatnonzero(np.isin(self.targets, keep_tracks))
        segs = [self.sorted_sims[self.offsets[i]:self.offsets[i + 1]] for i in idx]
        out = Block(n_src=self.n_src, n_src_rep=self.n_src_rep, targets=self.targets[idx], times=self.times[idx], n_tgt=self.n_tgt[idx],
                    n_tgt_rep=self.n_tgt_rep[idx], max=self.max[idx], mean=self.mean[idx], median=self.median[idx], rep=self.rep[idx],
                    sorted_sims=np.concatenate(segs).astype(np.float32) if segs else np.zeros(0, np.float32),
                    offsets=np.concatenate([[0], np.cumsum(np.diff(self.offsets)[idx])]).astype(np.int64), src_img=self.src_img)
        if len(self.pair_img):
            col = np.isin(img_track[self.pair_img], keep_tracks)
            out.pair_img = self.pair_img[col]
            out.pair_mat = np.ascontiguousarray(self.pair_mat[:, col])
        else:
            out.pair_mat = np.zeros((len(self.src_img), 0), np.float32) if len(self.src_img) else self.pair_mat
        return out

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

    def values(self, method: str, ks) -> np.ndarray:
        """方法 method のスコア。ks = 上位k%平均の k（3 つ。topk1〜3 はそれぞれの k）。"""
        i = topk_index(method)
        return self.topk(float(ks[i])) if i is not None else getattr(self, method)


def compute_block(src_emb: np.ndarray, src_times, gal_emb: np.ndarray, gal_track: np.ndarray, gal_times: np.ndarray,
                  merge_sec: float, exclude_track: int | None = None, exclude_image: int | None = None,
                  src_ids=None, gal_ids=None) -> Block:
    """検索元の画像（src_emb: (N, d)・src_times）と比較対象の画像（gal_emb: (G, d)。gal_track = 画像ごとの追跡IDの番号で、
    同じ追跡IDが連続して並ぶこと。gal_times = 画像ごとの時刻）から、追跡IDごとのスコアを出す。特徴量は L2 正規化済み。
    exclude_track = 検索先に入れない追跡ID（検索元自身）。exclude_image = 組に入れない比較対象の画像（検索元の画像そのもの）。
    src_ids / gal_ids = 検索元・比較対象の画像の番号（画像表の番号）。渡すと画像ペア単位のデータ（src_img / pair_img / pair_mat）も残す。
    画像ペアの類似度は追跡ID単位のスコアと同じ行列から取るので、両方の単位で同じ値になる。"""
    n = len(src_emb)
    pairs = src_ids is not None and gal_ids is not None

    def empty() -> Block:
        b = Block(n_src=n)
        if pairs:
            b.src_img = np.asarray(src_ids, np.int32)
            b.pair_mat = np.zeros((n, 0), np.float32)
        return b

    if n == 0 or len(gal_emb) == 0:
        return empty()
    keep = np.ones(len(gal_emb), bool)
    if exclude_image is not None:
        keep[exclude_image] = False
    if exclude_track is not None:
        keep &= gal_track != exclude_track
    gal_emb, gal_track, gal_times = gal_emb[keep], gal_track[keep], gal_times[keep]
    if len(gal_emb) == 0:
        return empty()
    if np.any(np.diff(gal_track) < 0):
        raise ValueError("比較対象の画像は追跡IDの番号順に並べてください")
    sim = (np.asarray(src_emb, np.float32) @ np.asarray(gal_emb, np.float32).T)
    src_rep = rep_vectors(src_emb, src_times, merge_sec)
    tracks, starts = np.unique(gal_track, return_index=True)
    ends = np.append(starts[1:], len(gal_track))
    k = len(tracks)
    blk = Block(n_src=n, n_src_rep=len(src_rep), targets=tracks.astype(np.int32), times=np.zeros(k), n_tgt=np.zeros(k, np.int32),
                n_tgt_rep=np.zeros(k, np.int32), max=np.zeros(k), mean=np.zeros(k), median=np.zeros(k), rep=np.zeros(k))
    if pairs:
        blk.src_img = np.asarray(src_ids, np.int32)
        blk.pair_img = np.asarray(gal_ids, np.int32)[keep]
        blk.pair_mat = np.ascontiguousarray(sim, np.float32)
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


def ranks_among_others(vals, others) -> np.ndarray:
    """rank_among_others を多数の値に（自分より高い他人の数 + 1。同点は上位）。画像ペア単位で他人の組が多いとき用。"""
    s = np.sort(np.asarray(others, np.float64))
    return 1 + len(s) - np.searchsorted(s, np.asarray(vals, np.float64), side="right")


# ---- 画像ペア単位 ----
@dataclass
class PairView:
    """検索元 1 つ × 閾値 1 つの画像ペア（検索元の画像 N 枚 × 検索先の画像 G 枚を 1 組ずつ。検索元の画像ごとに G 組ずつ並ぶ）。"""
    sims: np.ndarray        # (P,) 類似度
    src_img: np.ndarray     # (P,) 検索元の画像（画像表の番号。比較対象に無い画像は -1）
    tgt_img: np.ndarray     # (P,) 検索先の画像（画像表の番号）
    track: np.ndarray       # (P,) 検索先の追跡ID（tracks の添字）
    same: np.ndarray        # (P,) 同一人物として指定した追跡IDの画像か

    def __len__(self) -> int:
        return len(self.sims)


def pair_view(blk: Block, img_track: np.ndarray, same: set[int]) -> PairView:
    n = len(blk.src_img)
    g = len(blk.pair_img)
    sims = np.asarray(blk.pair_mat, np.float32).reshape(-1) if n and g else np.zeros(0, np.float32)
    tgt = np.tile(blk.pair_img, n).astype(np.int32)
    track = np.asarray(img_track, np.int32)[tgt] if len(tgt) else np.zeros(0, np.int32)
    return PairView(sims=sims, src_img=np.repeat(blk.src_img, g).astype(np.int32), tgt_img=tgt, track=track,
                    same=np.isin(track, np.array(sorted(same), np.int32)))


@dataclass
class PairSameStat:
    """同一人物の追跡ID 1 つと検索元の画像ペアのまとめ（他人と比べるのは、同じ検索元の他人の画像ペア 1 組ずつ）。"""
    n: int                  # 本人の画像ペアの数
    max: float
    median: float
    min: float
    best_rank: int          # 一番高い本人の組が、他人の画像ペアの中で何位か（同点は上位）
    worst_rank: int         # 一番低い本人の組の順位
    n_first: int            # 順位 1 位（他人の画像ペアの最高以上）の本人の組の数
    diff: float             # 最高 − 他人の画像ペアの最高（他人が無ければ nan）


def pair_same_stats(pv: PairView, tracks: list[int]) -> list[PairSameStat | None]:
    """tracks（同一人物の追跡ID）ごとのまとめ。その閾値で画像ペアが無い追跡IDは None。"""
    oth = pv.sims[~pv.same].astype(np.float64)
    oth_max = float(oth.max()) if len(oth) else float("nan")
    out: list[PairSameStat | None] = []
    for t in tracks:
        v = pv.sims[pv.same & (pv.track == t)].astype(np.float64)
        if not len(v):
            out.append(None)
            continue
        r = ranks_among_others(v, oth) if len(oth) else np.ones(len(v), np.int64)
        out.append(PairSameStat(n=len(v), max=float(v.max()), median=float(np.median(v)), min=float(v.min()),
                                best_rank=int(r.min()), worst_rank=int(r.max()), n_first=int(np.sum(r == 1)),
                                diff=float(v.max()) - oth_max if len(oth) else float("nan")))
    return out
