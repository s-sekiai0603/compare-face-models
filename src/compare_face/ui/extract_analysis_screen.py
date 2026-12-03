"""抽出画像分析画面。顔サイズ別精度検証画面の比較対象フォルダの「分析」ボタンから独立したウィンドウとして開く。
比較対象フォルダ直下の抽出履歴.json を一覧にし、「集計」で指定した顔の高さ以上の画像の数などを集計する（処理は core/report/extract_analysis.py）。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core.report.extract_analysis import DEFAULT_MIN_FACE_HEIGHT, list_tracks, load_history, summarize_face_height
from .extract_image_list_screen import ImageListScreen
from .widgets import CopyTable, GateFilterRow, fixed_label, table_to_tsv

TITLE = "抽出画像分析"
HISTORY_INFO_LABELS = [
    ("executed_at", "実行日時"), ("interval_sec", "出力間隔(秒)"), ("estimate_foot", "足元推定"),
    ("fisheye_correct", "魚眼補正"), ("cancelled", "キャンセル"),
]
HISTORY_HEADERS = ["カメラID", "撮影場所", "映像ファイル", "追跡ID数", "画像数", "キャンセル"]


def _fill(table: CopyTable, rows: list[list]) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            item = QTableWidgetItem(str(v))
            if isinstance(v, int) and not isinstance(v, bool):
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(r, c, item)
    table.resizeColumnsToContents()


class ExtractAnalysisScreen(QWidget):
    def __init__(self, gallery_dir: str, gate_settings: dict):
        """gate_settings: GateFilterRow の設定キー（report_face_gate など）。顔サイズ別精度検証画面の現在の入力を初期値にする。"""
        super().__init__()
        self.setWindowTitle(TITLE)
        self.setWindowFlag(Qt.Window, True)
        self.resize(900, 760)
        self.gallery_dir = Path(gallery_dir)
        self._tracks: list = []

        root = QVBoxLayout(self)
        title = QLabel(TITLE)
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        root.addWidget(title)
        path_edit = QLineEdit(gallery_dir)
        path_edit.setReadOnly(True)
        row = QHBoxLayout()
        row.addWidget(fixed_label("比較対象フォルダ:"))
        row.addWidget(path_edit, 1)
        root.addLayout(row)

        # 抽出履歴
        root.addWidget(QLabel("抽出履歴（抽出履歴.json）"))
        self.history_info = QLabel("")
        self.history_info.setWordWrap(True)
        self.history_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(self.history_info)
        self.history_table = CopyTable(HISTORY_HEADERS)
        root.addWidget(self.history_table, 1)

        # 集計（顔の採用基準で絞り込んでから、顔の高さで数える）
        self.gate_row = GateFilterRow(gate_settings)
        root.addWidget(self.gate_row)
        hrow = QHBoxLayout()
        hrow.addWidget(fixed_label("顔の高さ:"))
        self.height_spin = QSpinBox()
        self.height_spin.setRange(0, 100000)
        self.height_spin.setValue(DEFAULT_MIN_FACE_HEIGHT)
        self.height_spin.setSuffix(" px")
        hrow.addWidget(self.height_spin)
        hrow.addWidget(QLabel("以上"))
        self.btn_run = QPushButton("集計")
        self.btn_run.clicked.connect(self._on_run)
        hrow.addWidget(self.btn_run)
        self.btn_copy = QPushButton("結果をコピー")
        self.btn_copy.clicked.connect(self._copy)
        hrow.addWidget(self.btn_copy)
        self.btn_list = QPushButton("画像一覧表示")
        self.btn_list.setEnabled(False)  # 集計後に活性にする
        self.btn_list.clicked.connect(self._show_list)
        hrow.addWidget(self.btn_list)
        hrow.addStretch()
        root.addLayout(hrow)

        self.result_table = CopyTable(["区分", "追跡IDの数", "指定した顔の高さ以上の画像を持つ追跡IDの数", "指定した顔の高さ以上の画像の数"])
        root.addWidget(self.result_table, 1)
        self.status = QLabel("")
        root.addWidget(self.status)

        self._load_history()

    def _load_history(self) -> None:
        hist = load_history(self.gallery_dir)
        if hist is None:
            self.history_info.setText("比較対象フォルダ直下に抽出履歴.json がない（または読み込めません）。")
            self.history_table.setRowCount(0)
            return
        self.history_info.setText("　".join(f"{label}: {hist[k]}" for k, label in HISTORY_INFO_LABELS if k in hist))
        _fill(self.history_table, [
            [v.get("camera_id", ""), v.get("location", ""), v.get("file_name", ""), v.get("tracks", ""), v.get("images", ""), v.get("cancelled", "")]
            for v in hist.get("videos", []) if isinstance(v, dict)])

    def _on_run(self) -> None:
        if not self.gallery_dir.is_dir():
            QMessageBox.warning(self, TITLE, "比較対象フォルダが見つかりません。")
            return
        self.btn_run.setEnabled(False)
        self.status.setText("集計中...")
        QApplication.processEvents()
        try:
            res = summarize_face_height(self.gallery_dir, float(self.height_spin.value()), self.gate_row.value())
            self._tracks = list_tracks(self.gallery_dir)  # 画像一覧は集計した時点の追跡IDを表示する
        except Exception as e:
            self.status.setText("失敗しました")
            QMessageBox.critical(self, TITLE, f"エラーが発生しました:\n{type(e).__name__}: {e}")
            return
        finally:
            self.btn_run.setEnabled(True)
        rows = [["全体", res.total.tracks, res.total.tracks_over, res.total.images_over]]
        rows += [[f"カメラ {name}", c.tracks, c.tracks_over, c.images_over] for name, c in res.cameras.items()]
        _fill(self.result_table, rows)
        self.btn_list.setEnabled(True)
        self.status.setText(f"集計しました（顔の採用基準: {self.gate_row.value().describe()} / 顔の高さ {self.height_spin.value()} px 以上）")

    def _show_list(self) -> None:
        self._list_screen = ImageListScreen(self._tracks, str(self.gallery_dir))
        self._list_screen.show()

    def _copy(self) -> None:
        QApplication.clipboard().setText(table_to_tsv(self.result_table, selected_only=False))
