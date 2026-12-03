from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core.common.settings import load_settings, save_settings
from ..core.extract.history import FisheyeConfigError, load_fisheye_lambdas
from ..core.extract.video_scanner import VideoInfo, format_duration, scan_videos
from .worker import ExtractWorker

HEADERS = ["選択", "ロケーション", "カメラID", "撮影日時", "映像の長さ", "ファイル名"]


class ExtractScreen(QWidget):
    back_requested = Signal()

    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        self.videos: list[VideoInfo] = []
        self.worker: ExtractWorker | None = None

        layout = QVBoxLayout(self)
        self.root_edit = self._folder_row(layout, "映像ルートフォルダ", self.settings["video_root"], self._pick_root)
        self.out_edit = self._folder_row(layout, "顔画像出力先", self.settings["output_root"], self._pick_out)

        row = QHBoxLayout()
        row.addWidget(QLabel("抽出頻度(秒)"))
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.1, 3600.0)
        self.interval.setSingleStep(0.1)
        self.interval.setDecimals(1)
        self.interval.setValue(float(self.settings["interval_sec"]))
        row.addWidget(self.interval)
        row.addWidget(QLabel("（追跡IDごとに、顔が取れたフレームを基準にこの間隔で出力）"))
        row.addStretch()
        btn_reload = QPushButton("一覧更新")
        btn_reload.clicked.connect(self.reload_list)
        btn_all = QPushButton("全選択")
        btn_none = QPushButton("全解除")
        btn_all.clicked.connect(lambda: self._set_all_checked(True))
        btn_none.clicked.connect(lambda: self._set_all_checked(False))
        row.addWidget(btn_all)
        row.addWidget(btn_none)
        row.addWidget(btn_reload)
        layout.addLayout(row)

        self.cb_estimate_foot = QCheckBox("足元座標取得不可の場合は動きから座標推測")
        self.cb_estimate_foot.setChecked(bool(self.settings["estimate_foot"]))
        self.cb_estimate_foot.setToolTip(
            "足首が信頼度不足で取れない場合、同じ追跡IDのそれまでの足首の遷移から足元（foot_xy）を推測して出力する（X は顔 bbox の左右の中央、Y は遷移からの推測）。"
            "それまでの足首が無い場合は、それ以降の遷移から後追いで推測する（foot_source は estimated_past / estimated_future）")
        layout.addWidget(self.cb_estimate_foot)

        hrow = QHBoxLayout()
        self.cb_min_face_h = QCheckBox("顔の高さの条件を有効にする")
        self.cb_min_face_h.setChecked(bool(self.settings.get("extract_min_face_height_on", False)))
        self.cb_min_face_h.setToolTip("オンの場合、検出した顔の高さが指定値未満の顔画像は抽出しない")
        self.min_face_h = QSpinBox()
        self.min_face_h.setRange(1, 10000)
        self.min_face_h.setSuffix(" px")
        self.min_face_h.setValue(int(self.settings.get("extract_min_face_height", 40)))
        self.min_face_h.setEnabled(self.cb_min_face_h.isChecked())
        self.cb_min_face_h.toggled.connect(self.min_face_h.setEnabled)
        hrow.addWidget(self.cb_min_face_h)
        hrow.addWidget(QLabel("顔の高さ（これ未満は抽出しない）"))
        hrow.addWidget(self.min_face_h)
        hrow.addStretch()
        layout.addLayout(hrow)

        self.cb_fisheye = QCheckBox("魚眼補正して抽出")
        self.cb_fisheye.setChecked(bool(self.settings["fisheye_correct"]))
        self.cb_fisheye.setToolTip(
            "各フレームをカメラ設定ファイル（<カメラID>.json）の歪み補正で魚眼補正してから処理する（垂直補正はしない）。"
            "全身画像・顔画像・追跡ID json の座標は補正後のフレームのものになり、日時フォルダ直下に抽出履歴.json を出力する。"
            "以降のレポート等は履歴を見て補正済みとして扱う")
        layout.addWidget(self.cb_fisheye)
        self.camera_edit = self._folder_row(layout, "カメラ設定フォルダ", self.settings["extract_camera_dir"], self._pick_camera)

        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)

        self.status = QLabel("")
        self.bar = QProgressBar()
        layout.addWidget(self.status)
        layout.addWidget(self.bar)

        btns = QHBoxLayout()
        self.btn_back = QPushButton("戻る")
        self.btn_run = QPushButton("抽出実行")
        self.btn_cancel = QPushButton("キャンセル")
        self.btn_cancel.setEnabled(False)
        for b in (self.btn_back, self.btn_run, self.btn_cancel):
            btns.addWidget(b)
        layout.addLayout(btns)
        self.btn_back.clicked.connect(self.back_requested.emit)
        self.btn_run.clicked.connect(self.run_extract)
        self.btn_cancel.clicked.connect(lambda: self.worker and self.worker.cancel())

        if self.root_edit.text():
            self.reload_list()

    def _folder_row(self, parent: QVBoxLayout, label: str, value: str, slot) -> QLineEdit:
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit(value)
        edit.setReadOnly(True)
        btn = QPushButton("選択...")
        btn.clicked.connect(slot)
        row.addWidget(edit, 1)
        row.addWidget(btn)
        parent.addLayout(row)
        return edit

    def _pick_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "映像ルートフォルダを選択", self.root_edit.text())
        if d:
            self.root_edit.setText(d)
            self._save()
            self.reload_list()

    def _pick_out(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "顔画像出力先を選択", self.out_edit.text())
        if d:
            self.out_edit.setText(d)
            self._save()

    def _pick_camera(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "カメラ設定フォルダを選択", self.camera_edit.text())
        if d:
            self.camera_edit.setText(d)
            self._save()

    def _save(self) -> None:
        self.settings.update(video_root=self.root_edit.text(), output_root=self.out_edit.text(),
                             interval_sec=round(self.interval.value(), 1),
                             estimate_foot=self.cb_estimate_foot.isChecked(),
                             extract_min_face_height_on=self.cb_min_face_h.isChecked(),
                             extract_min_face_height=self.min_face_h.value(),
                             fisheye_correct=self.cb_fisheye.isChecked(), extract_camera_dir=self.camera_edit.text())
        save_settings(self.settings)

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.Checked if checked else Qt.Unchecked
        for r in range(self.table.rowCount()):
            self.table.item(r, 0).setCheckState(state)

    def reload_list(self) -> None:
        self.videos = scan_videos(Path(self.root_edit.text())) if self.root_edit.text() else []
        self.table.setRowCount(len(self.videos))
        for r, v in enumerate(self.videos):
            vals = [v.location, v.camera_id, v.captured_text, format_duration(v.duration_sec), v.file_name]
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk.setCheckState(Qt.Unchecked)
            self.table.setItem(r, 0, chk)
            for c, text in enumerate(vals, start=1):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.status.setText(f"{len(self.videos)} 件の映像が見つかりました")

    def run_extract(self) -> None:
        rows = [r for r in range(self.table.rowCount()) if self.table.item(r, 0).checkState() == Qt.Checked]
        if not rows:
            QMessageBox.warning(self, "顔画像抽出", "チェックボックスで映像を選択してください。")
            return
        if not self.out_edit.text():
            QMessageBox.warning(self, "顔画像抽出", "顔画像出力先を指定してください。")
            return
        self._save()  # 抽出実行時の頻度を次回の既定値にする
        videos = [self.videos[r] for r in rows]
        fisheye = self.cb_fisheye.isChecked()
        if fisheye:  # 実行直後に設定ファイルを確認する（不備があれば抽出しない）
            try:
                load_fisheye_lambdas(self.camera_edit.text(), [v.camera_id for v in videos])
            except FisheyeConfigError as e:
                QMessageBox.critical(self, "顔画像抽出", str(e))
                return
        inputs = {
            "video_root": self.root_edit.text(), "output_root": self.out_edit.text(),
            "selected_videos": [str(v.path) for v in videos],
        }
        self.worker = ExtractWorker(videos, Path(self.out_edit.text()), self.interval.value(),
                                    self.cb_estimate_foot.isChecked(), fisheye, self.camera_edit.text(), inputs,
                                    min_face_height=float(self.min_face_h.value()) if self.cb_min_face_h.isChecked() else None)
        self.worker.status.connect(self.status.setText)
        self.worker.progress.connect(self._on_progress)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self._set_running(True)
        self.bar.setValue(0)
        self.worker.start()

    def _set_running(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_back.setEnabled(not running)
        self.btn_cancel.setEnabled(running)

    def _on_progress(self, idx: int, n: int, frame: int, total: int) -> None:
        if total > 0:
            self.bar.setValue(int((idx + frame / total) / n * 100))

    def _on_done(self, results: list, out_dir: str, cancelled: bool) -> None:
        self._set_running(False)
        tracks = sum(r.track_count for r in results)
        faces = sum(r.image_count for r in results)
        self.bar.setValue(100 if not cancelled else self.bar.value())
        QMessageBox.information(
            self, "顔画像抽出", f"{'キャンセルしました' if cancelled else '完了しました'}\n"
            f"映像: {len(results)} 本 / 追跡ID: {tracks} / 顔画像: {faces} 枚"
            f"（うち採用基準外 {sum(r.rejected_count for r in results)} 枚、無効 {sum(r.invalid_count for r in results)} 枚）"
            f"\n出力先: {out_dir}")

    def _on_failed(self, msg: str) -> None:
        self._set_running(False)
        QMessageBox.critical(self, "顔画像抽出", f"エラーが発生しました:\n{msg}")
