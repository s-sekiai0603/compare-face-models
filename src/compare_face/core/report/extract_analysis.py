"""抽出画像分析。比較対象フォルダ（出力先ルート\\日時\\カメラID\\映像名\\追跡ID\\<追跡ID>.json）の各 json から、
指定した顔の高さ以上の顔画像の枚数を集計する。画面は ui/extract_analysis_screen.py。
顔の高さの求め方・除外するフォルダ（old / 検索元セット置き場）は指定顔サイズマッピング（face_size_map.py）と同じ。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..extract.history import HISTORY_FILE_NAME
from .face_size_map import _face_height
from .gallery import GalleryEntry, _shoulder_reverse, in_excluded_dir, in_query_sets_dir
from .gate import GateFilter

DEFAULT_MIN_FACE_HEIGHT = 40


@dataclass
class Counts:
    tracks: int = 0           # 追跡IDの数
    tracks_over: int = 0      # 指定した顔の高さ以上の画像を持つ追跡IDの数
    images_over: int = 0      # 指定した顔の高さ以上の画像の数


@dataclass
class Summary:
    total: Counts = field(default_factory=Counts)
    cameras: dict[str, Counts] = field(default_factory=dict)  # カメラID（フォルダ名）ごと


def load_history(gallery_dir: Path) -> dict | None:
    """比較対象フォルダ直下の抽出履歴.json。無い・読めないときは None。"""
    try:
        d = json.loads((Path(gallery_dir) / HISTORY_FILE_NAME).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _entry_of(im: dict, track_dir: Path) -> GalleryEntry:
    """採用基準の判定（GateFilter.reason）に必要な値だけを json の 1 画像から取り出す。"""
    return GalleryEntry(
        face_path=track_dir, body_path=None, track_dir=track_dir, camera_id="", video_name="", track_id=track_dir.name, ts="",
        eye_ratio=im.get("eye_ratio"), gate_reason=im.get("gate_reason") or "", face_visible=im.get("face_visible"),
        crop_min_side=im.get("crop_min_side"), shoulder_reverse=_shoulder_reverse(im), invalid=bool(im.get("invalid", False)))


MAX_BODY_IMAGES = 3  # 画像一覧に出す外見画像の最大数（大きい順）


@dataclass
class TrackRow:
    """画像一覧の 1 行 = 1 追跡ID。"""
    camera_id: str
    video_file: str
    track_id: str
    first_ts: str             # 顔画像・外見画像のファイル名のタイムスタンプで一番早いもの（無ければ ""）
    first_seconds: float      # first_ts の時刻(秒)。読めなければ inf（並び順の最後）
    track_dir: Path
    faces: list[Path] = field(default_factory=list)   # 顔画像（全て、時刻順）
    bodies: list[Path] = field(default_factory=list)  # 外見画像（json の大きさの大きい順に最大 MAX_BODY_IMAGES）


def _ts_seconds(ts: str) -> float:
    from .gallery import _TS_RE
    from datetime import datetime
    m = _TS_RE.match(ts)
    if m:
        try:
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            return dt.timestamp() + (int(m.group(3)) / 1000 if m.group(3) else 0.0)
        except ValueError:
            pass
    return float("inf")


def _bbox_area(im: dict) -> float:
    try:
        b = im.get("bbox_xyxy")
        return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    except (TypeError, ValueError, IndexError):
        return 0.0


def list_tracks(gallery_dir: Path) -> list[TrackRow]:
    """比較対象フォルダ配下の追跡ID（<追跡ID>.json があるフォルダ）を 1 件ずつ返す（対象フォルダは summarize_face_height と同じ）。
    顔画像は追跡IDフォルダ直下の *_face.jpg 全て、外見画像は json の images のうち切り出し枠（bbox_xyxy）の面積が大きい順に最大 MAX_BODY_IMAGES 件。"""
    gallery_dir = Path(gallery_dir)
    rows: list[TrackRow] = []
    for jp in sorted(gallery_dir.rglob("*.json")):
        track_dir = jp.parent
        if jp.stem != track_dir.name or in_query_sets_dir(jp, gallery_dir) or in_excluded_dir(jp, gallery_dir):
            continue
        video_dir = track_dir.parent
        camera_dir = video_dir.parent
        if camera_dir == video_dir:
            continue
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        faces = sorted(track_dir.glob("*_face.jpg"), key=lambda p: p.name)
        bodies_all = []
        for im in data.get("images", []):
            if not isinstance(im, dict) or not im.get("file_body"):
                continue
            p = track_dir / im["file_body"]
            if p.is_file():
                bodies_all.append((_bbox_area(im), p))
        bodies_all.sort(key=lambda t: -t[0])
        bodies = [p for _, p in bodies_all[:MAX_BODY_IMAGES]]
        tss = [p.name.rsplit("_", 1)[0] for p in faces]
        tss += [p.name.rsplit("_", 1)[0] for _, p in bodies_all]
        first_ts = min(tss, key=_ts_seconds, default="")
        rows.append(TrackRow(
            camera_id=camera_dir.name, video_file=data.get("video_file") or video_dir.name, track_id=track_dir.name,
            first_ts=first_ts, first_seconds=_ts_seconds(first_ts) if first_ts else float("inf"),
            track_dir=track_dir, faces=faces, bodies=bodies))
    return rows


def summarize_face_height(gallery_dir: Path, min_face_height: float, gate_filter: GateFilter | None = None) -> Summary:
    """追跡IDごとの json の images から、顔の高さ（face_height、無ければ face_bbox_xyxy の高さ）が min_face_height 以上の画像を数える。
    gate_filter（顔の採用基準）を渡すと、基準に外れた画像と無効画像（invalid）を除いてから数える（追跡IDの数は絞り込みに関係なく全体の数）。
    顔の高さが分からない画像は「以上」に数えない。カメラは大文字小文字を区別せず、最初に見つかったフォルダ名で表示する。"""
    gallery_dir = Path(gallery_dir)
    out = Summary()
    names: dict[str, str] = {}
    for jp in sorted(gallery_dir.rglob("*.json")):
        track_dir = jp.parent
        if jp.stem != track_dir.name or in_query_sets_dir(jp, gallery_dir) or in_excluded_dir(jp, gallery_dir):
            continue
        camera_dir = track_dir.parent.parent  # 追跡ID → 映像名 → カメラID
        if camera_dir == track_dir.parent:
            continue
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        n = 0
        for im in data.get("images", []):
            if gate_filter is not None:
                e = _entry_of(im, track_dir)
                if e.invalid or gate_filter.reason(e):
                    continue
            h = _face_height(im)
            if h is not None and h >= min_face_height:
                n += 1
        key = camera_dir.name.lower()
        cam = out.cameras.setdefault(names.setdefault(key, camera_dir.name), Counts())
        for c in (out.total, cam):
            c.tracks += 1
            c.images_over += n
            if n:
                c.tracks_over += 1
    out.cameras = dict(sorted(out.cameras.items(), key=lambda kv: kv[0].lower()))
    return out
