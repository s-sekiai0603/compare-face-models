r"""追跡ID情報の書式と、比較対象フォルダの追跡ID索引。

書式: (カメラID)|(動画ファイル)|(追跡ID)&(カメラID)|(動画ファイル)|(追跡ID)&...
  例: Cam4|20260311114210.mp4|41&Cam1|20260311113522.mp4|295
  "&" でつないだ追跡IDは同一人物。動画ファイルの拡張子は有っても無くてもよい（フォルダ名 = 拡張子なし）。
  カメラID・動画ファイル名の大文字小文字は区別しない。
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path

from ..report.gallery import GalleryEntry, entry_seconds, scan_gallery
from ..report.gate import GateFilter, apply_gate_filter

MIN_FACE_HEIGHT = 40  # 顔 bbox の高さがこれ未満の顔は採用しない(px)
ADOPT_GATE = GateFilter(face_visible=True, max_shoulder_reverse=0.10)  # 顔サイズ別精度検証の「骨格ルール True・肩の逆転 < 0.10」


@dataclass(frozen=True, eq=False)
class TrackKey:
    """追跡ID 1 件の識別子（カメラID・映像名(拡張子なし)・追跡ID。比較は大文字小文字を区別しない）。"""
    camera_id: str
    video_name: str
    track_id: str

    @property
    def norm(self) -> tuple[str, str, str]:
        return (self.camera_id.lower(), self.video_name.lower(), self.track_id.lower())

    def __eq__(self, other) -> bool:
        return isinstance(other, TrackKey) and self.norm == other.norm

    def __hash__(self) -> int:
        return hash(self.norm)

    def __lt__(self, other: "TrackKey") -> bool:
        return _sort_key(self) < _sort_key(other)

    def text(self, ext: str = ".mp4") -> str:
        return f"{self.camera_id}|{self.video_name}{ext}|{self.track_id}"

    def label(self) -> str:
        return f"{self.camera_id}/{self.video_name}/{self.track_id}"


def _natural(s: str) -> tuple[int, str]:
    return (0, f"{int(s):012d}") if s.isdigit() else (1, s)


def _sort_key(k: TrackKey):
    return (k.camera_id.lower(), k.video_name.lower(), _natural(k.track_id))


def _stem(video: str) -> str:
    v = video.strip()
    for ext in (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".ts", ".flv"):
        if v.lower().endswith(ext):
            return v[: -len(ext)]
    return v


def parse_group(line: str) -> list[TrackKey]:
    """1 行（同一人物の追跡ID情報）を TrackKey のリストにする。書式違反は ValueError。重複は 1 件にする。"""
    out: list[TrackKey] = []
    for part in line.strip().split("&"):
        part = part.strip()
        if not part:
            continue
        f = [x.strip() for x in part.split("|")]
        if len(f) != 3 or not all(f):
            raise ValueError(f"書式が正しくありません（(カメラID)|(動画ファイル)|(追跡ID)）: {part}")
        k = TrackKey(f[0], _stem(f[1]), f[2])
        if k not in out:
            out.append(k)
    if not out:
        raise ValueError("追跡ID情報が空です")
    return out


def parse_groups(text: str) -> list[list[TrackKey]]:
    """複数行のテキストを同一人物のグループ（1 行 = 1 名）のリストにする。空行は無視。行番号つきで ValueError を出す。"""
    groups = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            groups.append(parse_group(line))
        except ValueError as e:
            raise ValueError(f"{i} 行目: {e}") from e
    return groups


def format_group(group: list[TrackKey]) -> str:
    return "&".join(k.text() for k in group)


def format_groups(groups: list[list[TrackKey]]) -> str:
    return "\n".join(format_group(g) for g in groups)


def entry_key(e: GalleryEntry) -> TrackKey:
    return TrackKey(e.camera_id, e.video_name, e.track_id)


def has_fullwidth(text: str) -> bool:
    """全角文字（East Asian Width が F / W。ひらがな・カタカナ・漢字・全角英数記号など）を含むか。"""
    return any(unicodedata.east_asian_width(c) in ("F", "W") for c in text)


def in_fullwidth_dir(face: Path, root: Path) -> bool:
    """顔画像の直上のフォルダ（追跡IDフォルダ。old の中の画像なら old）の名前に全角文字を含むか。それより上の階層は見ない。
    ただし直上のフォルダが走査の起点そのものなら見ない（起点の名前は比較対象の判定に使わない）。"""
    return face.parent != root and has_fullwidth(face.parent.name)


def apply_adoption(entries: list[GalleryEntry]) -> int:
    """顔の採用条件（骨格ルール・肩の逆転 < 0.10・顔の高さ 40px 以上）を適用し、外した画像の数を返す。
    顔の高さが json に無い（None）画像は高さの判定をしない。"""
    n = apply_gate_filter(entries, ADOPT_GATE)
    for e in entries:
        if e.invalid or e.gate_excluded_reason:
            continue
        if e.face_height is not None and e.face_height < MIN_FACE_HEIGHT:
            e.gate_excluded_reason = f"顔の高さ {e.face_height:.0f}px < {MIN_FACE_HEIGHT}px"
            n += 1
    return n


class TrackIndex:
    """比較対象フォルダの全追跡ID。tracks = 採用画像（used）のある追跡ID → 画像、first_time = 追跡IDの最早時刻(秒。採用外の画像も含む)。"""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        if not self.root.is_dir():
            raise ValueError(f"比較対象フォルダが見つかりません: {self.root}")
        allow = [e for e in scan_gallery(self.root) if not in_fullwidth_dir(e.face_path, self.root)]   # 格納フォルダ名に全角文字を含む画像は比較対象外
        self.n_excluded = apply_adoption(allow)
        self.all_entries = allow
        self.tracks: dict[TrackKey, list[GalleryEntry]] = {}
        self.first_time: dict[TrackKey, float] = {}
        self.all_keys: set[TrackKey] = set()
        self.rejected: set[Path] = set()      # 人が不採用にした顔画像のパス（全追跡IDの全組合せで不採用にする）
        for e in allow:
            k = entry_key(e)
            self.all_keys.add(k)
            t = entry_seconds(e)
            if k not in self.first_time or t < self.first_time[k]:
                self.first_time[k] = t
            if e.used:
                self.tracks.setdefault(k, []).append(e)
        for v in self.tracks.values():
            v.sort(key=lambda x: x.ts)

    def candidates_of(self, key: TrackKey) -> list[GalleryEntry]:
        """採用条件を満たす画像（人が不採用にした画像も含む）。"""
        return self.tracks.get(key, [])

    def entries_of(self, key: TrackKey) -> list[GalleryEntry]:
        """採用画像。人が不採用にした顔画像（rejected）は除く。"""
        v = self.tracks.get(key, [])
        return [e for e in v if e.face_path not in self.rejected] if self.rejected else v

    def all_entries_of(self, key: TrackKey) -> list[GalleryEntry]:
        """採用外も含む画像（確認用の全身・顔画像表示）。"""
        return sorted((e for e in self.all_entries if entry_key(e) == key), key=lambda x: x.ts)

    def canonical(self, key: TrackKey) -> TrackKey | None:
        """フォルダ上の綴りの TrackKey（大文字小文字違いを吸収）。無ければ None。"""
        for k in self.all_keys:
            if k == key:
                return k
        return None
