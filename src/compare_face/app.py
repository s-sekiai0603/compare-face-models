from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication, QMainWindow, QStackedWidget

from .ui.camera_projection_screen import CameraProjectionScreen
from .ui.distance_pose_chart_screen import DistancePoseChartScreen
from .ui.extract_screen import ExtractScreen
from .ui.face_size_map_screen import FaceSizeMapScreen
from .ui.query_set_screen import QuerySetScreen
from .ui.report_screen import ReportScreen
from .ui.similarity_param_screen import SimilarityParamScreen
from .ui.similarity_report_screen import SimilarityReportScreen
from .ui.similarity_score_calc_screen import SimilarityScoreCalcScreen
from .ui.similarity_score_report_screen import SimilarityScoreReportScreen
from .ui.top_screen import TopScreen
from .ui.verify_face_size_screen import VerifyFaceSizeScreen


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("顔識別モデル比較ツール (compare-face-models)")
        self.resize(960, 720)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.top = TopScreen()
        self.stack.addWidget(self.top)
        self.top.extract_requested.connect(self.show_extract)
        self.top.report_requested.connect(self.show_report)
        self.top.query_set_requested.connect(self.show_query_set)
        self.top.verify_face_size_requested.connect(self.show_verify_face_size)
        self.top.face_size_map_requested.connect(self.show_face_size_map)
        self.top.camera_projection_requested.connect(self.show_camera_projection)
        self.top.distance_pose_chart_requested.connect(self.show_distance_pose_chart)
        self.top.similarity_param_requested.connect(self.show_similarity_param)
        self.top.similarity_report_requested.connect(self.show_similarity_report)
        self.top.score_calc_requested.connect(lambda: self._show(SimilarityScoreCalcScreen()))
        self.top.score_report_requested.connect(lambda: self._show(SimilarityScoreReportScreen()))

    def show_extract(self) -> None:
        # 画面を開くたびに生成し、前回保存した値を既定表示にする
        screen = ExtractScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def show_report(self) -> None:
        screen = ReportScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def show_query_set(self) -> None:
        screen = QuerySetScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def show_verify_face_size(self) -> None:
        screen = VerifyFaceSizeScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def show_face_size_map(self) -> None:
        screen = FaceSizeMapScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def show_camera_projection(self) -> None:
        screen = CameraProjectionScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def show_distance_pose_chart(self) -> None:
        screen = DistancePoseChartScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def show_similarity_param(self) -> None:
        screen = SimilarityParamScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def show_similarity_report(self) -> None:
        screen = SimilarityReportScreen()
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def _show(self, screen) -> None:
        """画面を開くたびに生成し、前回保存した値を既定表示にする。"""
        screen.back_requested.connect(lambda: self._back(screen))
        self.stack.addWidget(screen)
        self.stack.setCurrentWidget(screen)

    def _back(self, screen) -> None:
        self.stack.setCurrentWidget(self.top)
        self.stack.removeWidget(screen)
        screen.deleteLater()


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()
