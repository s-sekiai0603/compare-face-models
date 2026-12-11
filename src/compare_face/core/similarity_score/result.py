r"""類似スコアの算出結果（類似スコア算出画面が保存し、類似スコアレポート出力画面が読む）。

保存先: 比較対象フォルダ\similarity_score\類似スコア算出_<日時>.npz。組の類似度（高い順）も持つので、レポート出力時に
上位k%平均の k を変えられる（代表ベクトルのまとめる秒数は特徴量が要るので算出時に決まる）。
版 2 から、画像ペア単位で出すための画像表（img_*）と画像ペアの類似度（Block の src_img / pair_img / pair_mat）も持ち、
顔の高さは閾値「以上」（類似確率と同じ）。版 1（以前の算出結果）は閾値を「超える」で、画像ペア単位では出せない。
顔の縦横比率（min_aspect）は版を変えずに足した項目で、以前の算出結果には無い（読み込むと None = 使っていない）。
検索先の範囲（target_text。Excel の人物にしたときの説明）も版を変えずに足した項目で、以前の算出結果は空 = 全追跡ID。
この 2 つは使ったときだけファイルに書く（既定の設定の算出結果は、項目を知らない以前のツールでも読める）。
版 3 から、上位k%平均の k を 3 つ（topk_pcts）持ち、画像表に比較対象フォルダからの相対パス（img_rel。サマリに検索元の画像を
貼るため）も持つ。版 2 以前は k が 1 つ（topk_pct）なので、読み込むと k は既定の 3 つ（DEFAULT_TOPK_PCTS）にする
（組の類似度を持つので、どの k でも出せる）。版 2 の画像のパスは、比較対象フォルダからファイル名で探す（image_paths）。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from .scores import DEFAULT_TOPK_PCTS, THRESHOLDS, Block, PairView, pair_view

RESULT_DIR_NAME = "similarity_score"
RESULT_VERSION = 3
_BLOCK_FIELDS = ("targets", "times", "n_tgt", "n_tgt_rep", "max", "mean", "median", "rep", "sorted_sims", "offsets")
_PAIR_FIELDS = ("src_img", "pair_img", "pair_mat")
_IMG_FIELDS = ("img_track", "img_time", "img_name", "img_height", "img_rel")


@dataclass
class TrackInfo:
    camera_id: str
    video_name: str
    track_id: str
    first_time: float          # 登場時刻(秒)。版 3 = その追跡IDの画像の最早（採用外も含む。類似確率と同じ）/ 版 2 以前 = 採用画像の最早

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
    adopt_text: str                    # 顔の採用基準の説明（算出画面に出す。レポートには出さない）
    topk_pcts: tuple                   # 上位k%平均の k（3 つ。算出時の指定 = レポート出力の既定）
    merge_sec: float
    thresholds: tuple = THRESHOLDS
    min_aspect: float | None = None    # 顔の縦横比率（顔枠の横÷縦）の下限。これ未満の画像は使っていない。None = 使わない（以前の算出結果も None）
    target_text: str = ""              # 検索先を Excel の人物に絞ったときの説明（空 = 比較対象フォルダの全追跡ID。以前の算出結果も空）
    tracks: list[TrackInfo] = field(default_factory=list)
    sources: list[SourceInfo] = field(default_factory=list)
    groups_text: str = ""              # 同一人物の追跡ID情報（1 行 1 名）
    same_text: str = ""                # 検索元が画像のときに指定した、同一人物となるはずの追跡ID（1 行）
    counts: dict = field(default_factory=dict)       # 閾値(文字列) → {"images": 画像数, "tracks": 追跡ID数}（検索先全体。既定は比較対象フォルダ全体）
    missing: list[str] = field(default_factory=list)  # 指定したが比較対象フォルダに閾値以上の採用画像が無かった追跡ID
    skipped_sources: list[str] = field(default_factory=list)  # 検索元に選んだが閾値以上の採用画像が無いので飛ばした追跡ID
    version: int = RESULT_VERSION                     # 1 = 以前の算出結果（閾値を超える・画像ペアのデータなし）
    # 画像表（版 2 から）: 特徴量を出した比較対象の画像。Block の src_img / pair_img はこの番号
    img_track: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))    # 追跡ID（tracks の添字）
    img_time: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))   # 時刻(秒)
    img_name: np.ndarray = field(default_factory=lambda: np.zeros(0, "<U1"))        # ファイル名
    img_height: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # 顔の高さ(px)。記録が無ければ inf
    img_rel: np.ndarray = field(default_factory=lambda: np.zeros(0, "<U1"))         # 比較対象フォルダからの相対パス（版 3 から）
    blocks: dict = field(default_factory=dict)        # (検索元の番号, 閾値の番号) → Block

    def block(self, si: int, ti: int) -> Block:
        return self.blocks[(si, ti)]

    def same_set(self, si: int) -> set[int]:
        return set(self.sources[si].same)

    def subset(self, si: int) -> "ScoreResult":
        """検索元 si だけの算出結果（検索元ごとに別のレポートにするとき）。値は元と同じ（ブロックをそのまま使う）。
        比較対象に無い追跡ID（missing）は、その検索元の同一人物の行（画像なら指定した追跡ID）にあるものだけにする。"""
        from ..similarity_prob.spec import TrackKey, parse_groups
        src = self.sources[si]
        try:
            if src.kind == "track":
                me = TrackKey(src.camera_id, src.video_name, src.track_id)
                rows = [g for g in parse_groups(self.groups_text) if me in g]
            else:
                rows = parse_groups(self.same_text) if self.same_text else []
            mine = {k.label().lower() for g in rows for k in g}
            missing = [m for m in self.missing if m.lower() in mine]
        except ValueError:                  # 書式の読めない古い算出結果はそのまま
            missing = list(self.missing)
        return replace(self, sources=[src], blocks={(0, ti): b for (s, ti), b in self.blocks.items() if s == si}, missing=missing)

    def target_times(self, si: int, ti: int) -> np.ndarray:
        """検索先の追跡IDの登場時刻（targets の順。追跡IDの first_time = 分布図の横・一覧の登場時刻・サマリの出現時間で共通）。"""
        return np.array([self.tracks[int(t)].first_time for t in self.block(si, ti).targets], np.float64)

    # ---- 版による違い ----
    @property
    def height_ge(self) -> bool:
        """顔の高さを閾値「以上」で判定したか（版 2 から。版 1 は閾値を「超える」）。"""
        return self.version >= 2

    @property
    def has_pairs(self) -> bool:
        """画像ペア単位で出せるか（版 2 から）。"""
        return self.version >= 2

    def th_text(self, th: float) -> str:
        """閾値の表記（"40px 以上" / 版 1 は "40px 超"）。"""
        return f"{th:g}px 以上" if self.height_ge else f"{th:g}px 超"

    def need_text(self) -> str:
        """比べる画像の条件の表記（"40px 以上" / 縦横比率を使ったときは "40px 以上・縦横比率 0.48 以上"）。メッセージ用。"""
        aspect = "" if self.min_aspect is None else f"・縦横比率 {self.min_aspect:g} 以上"
        return self.th_text(min(self.thresholds)) + aspect

    # ---- 画像ペア単位 ----
    def pair_view(self, si: int, ti: int) -> PairView:
        if not self.has_pairs:
            raise ValueError("この算出結果には画像ペアのデータがありません（以前の版の算出結果）。類似スコア算出で算出し直してください")
        return pair_view(self.block(si, ti), self.img_track, self.same_set(si))

    def total_image_pairs(self) -> int:
        return int(sum(b.pair_mat.size for b in self.blocks.values())) if self.has_pairs else 0

    def image_label(self, i: int, image_path: str = "") -> str:
        """画像表の番号 → ファイル名（-1 = 比較対象に無い検索元の画像なら image_path のファイル名）。"""
        return str(self.img_name[i]) if i >= 0 else Path(image_path).name

    def image_paths(self, ids) -> list[Path | None]:
        """画像表の番号 → 画像ファイルのパス（見つからなければ None）。版 3 は相対パスから。版 2 は相対パスを持たないので、
        比較対象フォルダの中をファイル名で探し、カメラID・動画・追跡IDのフォルダ名を含むものにする（無ければ None）。"""
        ids = [int(i) for i in ids]
        root = Path(self.gallery_dir)
        if len(self.img_rel) == len(self.img_name):
            return [root / str(self.img_rel[i]) for i in ids]
        want = {str(self.img_name[i]) for i in ids}
        found: dict[str, list[Path]] = {}
        for d, _dirs, files in os.walk(root):
            for f in files:
                if f in want:
                    found.setdefault(f, []).append(Path(d) / f)
        out: list[Path | None] = []
        for i in ids:
            cands = found.get(str(self.img_name[i]), [])
            tr = self.tracks[int(self.img_track[i])]
            fit = [p for p in cands if tr.camera_id in p.parts and tr.video_name in p.parts and tr.track_id in p.parts]
            out.append((fit or [None])[0])         # 追跡IDのフォルダまで合うものだけ（別の追跡IDの同じ名前の画像は使わない）
        return out

    def camera_order(self) -> list[str]:
        """分布図の段の並び = カメラIDの大きい順（Cam4 → Cam1）。"""
        return sorted({t.camera_id for t in self.tracks} | {s.camera_id for s in self.sources if s.camera_id},
                      key=_natural_key, reverse=True)

    def total_pairs(self) -> int:
        return int(sum(int(b.offsets[-1]) for b in self.blocks.values()))


def source_tag(src: SourceInfo, with_video: bool = False) -> str:
    """ファイル名に入れる検索元（with_video=False は "Cam3_29" / True は "Cam3_20260311120205_29" / 画像は "画像_xxx_face"）。"""
    import re
    if src.kind == "track":
        parts = [src.camera_id] + ([src.video_name] if with_video else []) + [src.track_id]
    else:
        parts = ["画像", Path(src.image_path).stem]
    return re.sub(r'[\\/:*?"<>|\s]+', "_", "_".join(parts))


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
    # blocks・画像表（配列）は asdict に通さない（丸ごとコピーされ、JSON にもできない）
    meta = asdict(replace(res, blocks={}, **{f: None for f in _IMG_FIELDS}))
    for f in ("blocks",) + _IMG_FIELDS:
        meta.pop(f)
    # 版を変えずに足した項目は、使ったときだけ書く（既定の設定の算出結果は、項目を知らない以前のツールでも読める）
    for f, unset in (("min_aspect", None), ("target_text", "")):
        if meta[f] == unset:
            meta.pop(f)
    meta["thresholds"] = list(res.thresholds)
    meta["topk_pcts"] = [float(k) for k in res.topk_pcts]
    meta["block_keys"] = [[si, ti, int(b.n_src), int(b.n_src_rep)] for (si, ti), b in sorted(res.blocks.items())]
    arrays = {"meta": np.array(json.dumps(meta, ensure_ascii=False))}
    fields = _BLOCK_FIELDS + (_PAIR_FIELDS if res.has_pairs else ())
    for (si, ti), b in res.blocks.items():
        for f in fields:
            arrays[f"b{si}_{ti}_{f}"] = getattr(b, f)
    if res.has_pairs:
        for f in _IMG_FIELDS:
            arrays[f] = np.asarray(getattr(res, f))
    np.savez_compressed(path, **arrays)
    return path


def load_result(path: Path | str) -> ScoreResult:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"算出結果のファイルが見つかりません: {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            meta.setdefault("version", 1)       # 版の無いファイル = 版 1（閾値を超える・画像ペアのデータなし）
            fields = _BLOCK_FIELDS + (_PAIR_FIELDS if meta["version"] >= 2 else ())
            blocks = {}
            for si, ti, n_src, n_src_rep in meta.pop("block_keys"):
                b = Block(n_src=n_src, n_src_rep=n_src_rep)
                for f in fields:
                    setattr(b, f, z[f"b{si}_{ti}_{f}"])
                blocks[(si, ti)] = b
            # 画像表は版 2 から（相対パス img_rel は版 3 から。無ければ空 = image_paths がファイル名で探す）
            imgs = {f: z[f] for f in _IMG_FIELDS if f in z.files} if meta["version"] >= 2 else {}
        meta["tracks"] = [TrackInfo(**t) for t in meta["tracks"]]
        meta["sources"] = [SourceInfo(**s) for s in meta["sources"]]
        meta["thresholds"] = tuple(float(t) for t in meta["thresholds"])
        meta.pop("topk_pct", None)            # 版 2 以前の k（1 つ）は使わず、既定の 3 つにする
        meta["topk_pcts"] = tuple(float(k) for k in meta.get("topk_pcts") or DEFAULT_TOPK_PCTS)
        return ScoreResult(**meta, **imgs, blocks=blocks)
    except (KeyError, ValueError, TypeError, OSError) as e:      # 形の違う npz（ほかの機能のファイルなど）も ValueError にする
        raise ValueError(f"算出結果を読み込めません（{path.name}）: {e}") from e
