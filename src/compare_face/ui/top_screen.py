from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGroupBox, QLabel, QPushButton, QVBoxLayout, QWidget


class TopScreen(QWidget):
    extract_requested = Signal()
    report_requested = Signal()
    query_set_requested = Signal()
    verify_face_size_requested = Signal()
    face_size_map_requested = Signal()
    camera_projection_requested = Signal()
    distance_pose_chart_requested = Signal()
    similarity_param_requested = Signal()
    similarity_report_requested = Signal()
    score_calc_requested = Signal()
    score_report_requested = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addStretch()
        title = QLabel("顔識別モデル比較ツール")
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        layout.addWidget(title)
        btn_extract = QPushButton("顔画像抽出")
        btn_report = QPushButton("レポート出力")
        btn_query_set = QPushButton("検索元セット検索（総当たり・全体検索）")
        btn_verify = QPushButton("顔サイズ別精度検証")
        btn_map = QPushButton("指定顔サイズ以上で見える画角範囲確認")
        btn_proj = QPushButton("カメラ画像の射影変換設定抽出")
        btn_chart = QPushButton("距離・顔向・顔識別精度チャート出力")
        # 類似確率（同一人物である確率）の 2 画面は同じ目的の機能なので 1 つのグループボックスに入れる
        prob_box = QGroupBox("類似確率（同一人物である確率）")
        prob_layout = QVBoxLayout(prob_box)
        btn_prob_param = QPushButton("類似確率パラメータ算出")
        btn_prob_report = QPushButton("類似確率レポート出力")
        for b in (btn_extract, btn_report, btn_query_set, btn_verify, btn_map, btn_proj, btn_chart):
            b.setMinimumHeight(48)
            layout.addWidget(b)
        for b in (btn_prob_param, btn_prob_report):
            b.setMinimumHeight(48)
            prob_layout.addWidget(b)
        layout.addWidget(prob_box)
        # 類似スコア（追跡ID × 追跡IDの画像の組の類似度を 1 つにまとめた値）の 2 画面も同じく 1 つのグループボックスに入れる
        score_box = QGroupBox("類似スコア算出（最大値・平均値・中央値・上位k%平均・代表ベクトル）")
        score_layout = QVBoxLayout(score_box)
        btn_score_calc = QPushButton("類似スコア算出")
        btn_score_report = QPushButton("類似スコアレポート出力")
        for b in (btn_score_calc, btn_score_report):
            b.setMinimumHeight(48)
            score_layout.addWidget(b)
        layout.addWidget(score_box)
        layout.addStretch()
        btn_score_calc.clicked.connect(self.score_calc_requested.emit)
        btn_score_report.clicked.connect(self.score_report_requested.emit)
        btn_extract.clicked.connect(self.extract_requested.emit)
        btn_report.clicked.connect(self.report_requested.emit)
        btn_query_set.clicked.connect(self.query_set_requested.emit)
        btn_verify.clicked.connect(self.verify_face_size_requested.emit)
        btn_map.clicked.connect(self.face_size_map_requested.emit)
        btn_proj.clicked.connect(self.camera_projection_requested.emit)
        btn_chart.clicked.connect(self.distance_pose_chart_requested.emit)
        btn_prob_param.clicked.connect(self.similarity_param_requested.emit)
        btn_prob_report.clicked.connect(self.similarity_report_requested.emit)
