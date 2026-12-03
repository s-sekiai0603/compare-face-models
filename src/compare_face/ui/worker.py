from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..core.extract.pipeline import run_extraction
from ..core.extract.video_scanner import VideoInfo


class ExtractWorker(QThread):
    status = Signal(str)
    progress = Signal(int, int, int, int)  # 映像index, 映像数, フレーム, 総フレーム
    done = Signal(list, str, bool)         # 結果一覧, 出力先, キャンセル有無
    failed = Signal(str)

    def __init__(self, videos: list[VideoInfo], output_root: Path, interval_sec: float,
                 estimate_foot: bool = False, fisheye_correct: bool = False, camera_dir: str = "",
                 inputs: dict | None = None, min_face_height: float | None = None):
        super().__init__()
        self.min_face_height = min_face_height
        self.fisheye_correct = fisheye_correct
        self.camera_dir = camera_dir
        self.inputs = inputs
        self.videos = videos
        self.output_root = output_root
        self.interval_sec = interval_sec
        self.estimate_foot = estimate_foot
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            results, run_dir = run_extraction(
                self.videos, self.output_root, self.interval_sec,
                status=self.status.emit, progress=self.progress.emit, is_cancelled=lambda: self._cancel,
                estimate_foot=self.estimate_foot, fisheye_correct=self.fisheye_correct,
                camera_dir=self.camera_dir, inputs=self.inputs,
                min_face_height=self.min_face_height)
            self.done.emit(results, str(run_dir), self._cancel)
        except Exception as e:
            self.failed.emit(str(e))
