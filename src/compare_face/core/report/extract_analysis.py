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
