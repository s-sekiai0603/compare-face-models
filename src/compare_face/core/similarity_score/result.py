r"""類似スコアの算出結果（類似スコア算出画面が保存し、類似スコアレポート出力画面が読む）。

保存先: 比較対象フォルダ\similarity_score\類似スコア算出_<日時>.npz。組の類似度（高い順）も持つので、レポート出力時に
上位k%平均の k を変えられる（代表ベクトルのまとめる秒数は特徴量が要るので算出時に決まる）。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from .scores import THRESHOLDS, Block

RESULT_DIR_NAME = "similarity_score"
_BLOCK_FIELDS = ("targets", "times", "n_tgt", "n_tgt_rep", "max", "mean", "median", "rep", "sorted_sims", "offsets")


@dataclass
class TrackInfo:
    camera_id: str
    video_name: str
    track_id: str
    first_time: float          # 採用画像（閾値なし）の最早時刻(秒)

    def label(self) -> str:
        return f"{self.camera_id}/{self.video_name}/{self.track_id}"


@dataclass
class SourceInfo:
    label: str                         # 表示名（"Cam1/20260311122723/62" / "画像 xxx_face.jpg"）
    kind: str                          # "track" / "image"
    track: int | None = None           # 検索元の追跡ID（tracks の添字。比較対象フォルダに無い画像なら None）
    camera_id: str = ""
    track_id: str = ""
    video_name: str = ""
    image_path: str = ""
    time: float | None = None          # 検索元の時刻（追跡IDの画像の時刻の中央値。分布図の赤の縦の点線）
    same: list[int] = field(default_factory=list)   # 同一人物として指定した追跡ID（tracks の添字。検索元自身は含めない）


@dataclass
class ScoreResult:
    gallery_dir: str
    created: str
    feature_model: str
    landmark_model: str
    adopt_text: str                    # 顔の採用基準の説明
    topk_pct: float
    merge_sec: float
    thresholds: tuple = THRESHOLDS
    tracks: list[TrackInfo] = field(default_factory=list)
    sources: list[SourceInfo] = field(default_factory=list)
    groups_text: str = ""              # 同一人物の追跡ID情報（1 行 1 名）
    same_text: str = ""                # 検索元が画像のときに指定した、同一人物となるはずの追跡ID（1 行）
    counts: dict = field(default_factory=dict)       # 閾値(文字列) → {"images": 画像数, "tracks": 追跡ID数}（比較対象フォルダ全体）
    missing: list[str] = field(default_factory=list)  # 指定したが比較対象フォルダに採用画像が無かった追跡ID
    blocks: dict = field(default_factory=dict)        # (検索元の番号, 閾値の番号) → Block

    def block(self, si: int, ti: int) -> Block:
        return self.blocks[(si, ti)]

    def same_set(self, si: int) -> set[int]:
        return set(self.sources[si].same)

    def camera_order(self) -> list[str]:
        """分布図の段の並び = カメラIDの大きい順（Cam4 → Cam1）。"""
        return sorted({t.camera_id for t in self.tracks} | {s.camera_id for s in self.sources if s.camera_id},
                      key=_natural_key, reverse=True)

    def total_pairs(self) -> int:
        return int(sum(int(b.offsets[-1]) for b in self.blocks.values()))


def _natural_key(s: str):
    import re
    return [(0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in re.split(r"(\d+)", s) if p]


def result_dir(gallery_dir: Path | str) -> Path:
    return Path(gallery_dir) / RESULT_DIR_NAME


def default_result_path(gallery_dir: Path | str, now: datetime | None = None) -> Path:
    now = now or datetime.now()
    return result_dir(gallery_dir) / f"類似スコア算出_{now:%Y%m%d_%H%M%S}.npz"


def save_result(path: Path | str, res: ScoreResult) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = asdict(replace(res, blocks={}))      # blocks（配列）は asdict に通さない（丸ごとコピーされる）
    meta.pop("blocks")
    meta["thresholds"] = list(res.thresholds)
    meta["block_keys"] = [[si, ti, int(b.n_src), int(b.n_src_rep)] for (si, ti), b in sorted(res.blocks.items())]
    arrays = {"meta": np.array(json.dumps(meta, ensure_ascii=False))}
    for (si, ti), b in res.blocks.items():
        for f in _BLOCK_FIELDS:
            arrays[f"b{si}_{ti}_{f}"] = getattr(b, f)
    np.savez_compressed(path, **arrays)
    return path


def load_result(path: Path | str) -> ScoreResult:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"算出結果のファイルが見つかりません: {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            blocks = {}
            for si, ti, n_src, n_src_rep in meta.pop("block_keys"):
                b = Block(n_src=n_src, n_src_rep=n_src_rep)
                for f in _BLOCK_FIELDS:
                    setattr(b, f, z[f"b{si}_{ti}_{f}"])
                blocks[(si, ti)] = b
        meta["tracks"] = [TrackInfo(**t) for t in meta["tracks"]]
        meta["sources"] = [SourceInfo(**s) for s in meta["sources"]]
        meta["thresholds"] = tuple(float(t) for t in meta["thresholds"])
        return ScoreResult(**meta, blocks=blocks)
    except (KeyError, ValueError, TypeError, OSError) as e:      # 形の違う npz（ほかの機能のファイルなど）も ValueError にする
        raise ValueError(f"算出結果を読み込めません（{path.name}）: {e}") from e
