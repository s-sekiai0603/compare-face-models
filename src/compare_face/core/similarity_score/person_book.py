r"""検証用人物の一覧（比較対象フォルダの「検証用人物の洗い出し【統合】.xlsx」）を読む（GUI 非依存）。

1 シート = 1 人。シート名「検証結果(№N)」の N が人物No。シートの B21 から表（見出し: №・人物・ロケーション・カメラID・時間・
映像ファイル名・映像開始時間・追跡ID・向き・備考）があり、1 行 = 1 追跡ID。見出しの行は「追跡ID」「カメラID」「映像ファイル名」の
ある行を上から探す（B21 でなくても読める）。追跡IDの空の行（カメラ・時間だけ書いてある行）は使えないので skipped に入れる。
類似スコア算出画面の「人物No」で選ぶと、その人の追跡IDを同一人物の追跡ID情報と検索元に入れる。時間・向きは画面の一覧にだけ出す。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path

from ..similarity_prob.spec import TrackKey, parse_group

PERSON_BOOK_NAME = "検証用人物の洗い出し【統合】.xlsx"
_SHEET_NO = re.compile(r"(?:№|No\.?|NO\.?|Ｎｏ)\s*(\d+)")
_NEEDED = ("カメラID", "映像ファイル名", "追跡ID")


@dataclass
class PersonTrack:
    key: TrackKey
    time: str = ""              # 時間（例 "12:09"）
    direction: str = ""         # 向き（例 "右斜め正面"）


@dataclass
class Person:
    no: int
    name: str = ""              # 人物（例 "Aさん"。1 行目の値）
    tracks: list[PersonTrack] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)      # 追跡IDの無い行（"Cam1 20260311122723 12:38"）

    def label(self) -> str:
        return f"№{self.no}" + (f" {self.name}" if self.name else "") + f"（追跡ID {len(self.tracks)} 件）"


def person_book_path(gallery_dir: Path | str) -> Path:
    return Path(gallery_dir) / PERSON_BOOK_NAME


def _text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (datetime, time)):
        return v.strftime("%H:%M")
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def read_person_book(path: Path | str) -> dict[int, Person]:
    """人物No → 人物（人物No の順）。ファイルが無い・読めないときは ValueError。"""
    from openpyxl import load_workbook
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"検証用人物の一覧が見つかりません: {path}")
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
    except Exception as e:      # 壊れた・開けないファイル
        raise ValueError(f"検証用人物の一覧を開けません（{path.name}）: {e}") from e
    out: dict[int, Person] = {}
    try:
        for ws in wb.worksheets:
            m = _SHEET_NO.search(ws.title)
            if not m:
                continue
            rows = list(ws.iter_rows(min_row=1, max_row=min(ws.max_row or 0, 2000), values_only=True))
            head = next((i for i, r in enumerate(rows) if all(n in [_text(v) for v in r] for n in _NEEDED)), None)
            if head is None:
                continue
            cols = {_text(v): j for j, v in enumerate(rows[head]) if _text(v)}
            p = Person(int(m.group(1)))
            for r in rows[head + 1:]:
                get = lambda n: _text(r[cols[n]]) if n in cols and cols[n] < len(r) else ""      # noqa: E731
                cam, video, tid = get("カメラID"), get("映像ファイル名"), get("追跡ID")
                if not p.name and get("人物"):
                    p.name = get("人物")
                if not tid:
                    if cam:                 # カメラは書いてあるが追跡IDが無い行（使えない）
                        p.skipped.append(" ".join(x for x in (cam, video[:-4] if video.lower().endswith(".mp4") else video, get("時間")) if x))
                    continue
                if not cam or not video:
                    p.skipped.append(f"追跡ID {tid}（カメラ・映像ファイル名が無い）")
                    continue
                try:                    # 同一人物の追跡ID情報と同じ読み方（動画ファイル名の拡張子の外し方も同じ）
                    key = parse_group(f"{cam}|{video}|{tid}")[0]
                except ValueError as e:
                    p.skipped.append(f"{cam} {video} {tid}（{e}）")
                    continue
                p.tracks.append(PersonTrack(key, get("時間"), get("向き")))
            out[p.no] = p
    finally:
        wb.close()
    return dict(sorted(out.items()))
