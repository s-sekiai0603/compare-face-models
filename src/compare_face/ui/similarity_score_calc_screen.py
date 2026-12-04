"""類似スコア算出画面。

検索元（追跡ID または顔画像）と比較対象フォルダの各追跡IDの類似スコア（平均値・中央値・上位k%平均・代表ベクトル。比べるために最大値も）を
顔の高さの閾値（20 / 40 / 60px 超）ごとに出し、分布図と同一人物の順位を画面で確かめて算出結果ファイルに保存する
（類似スコアレポート出力画面が読む）。処理本体は core/similarity_score/。"""
from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QRadioButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core.common.settings import load_similarity_score_calc_settings, save_similarity_score_calc_settings
from ..core.similarity_prob.compute import FEATURE_MODEL, LANDMARK_MODEL
from ..core.similarity_prob.spec import parse_group, parse_groups
from ..core.similarity_score.calc import ADOPT_TEXT, run_score_calc
from ..core.similarity_score.chart import preview_figure, same_rank_rows
from ..core.similarity_score.result import ScoreResult
from ..core.similarity_score.scores import CHART_METHODS, METHODS
from .similarity_common import FigureView, FuncWorker
from .widgets import add_path_row, fixed_label

TITLE = "類似スコア算出"


class SimilarityScoreCalcScreen(QWidget):
    back_requested = Signal()

    def __init__(self):
        super().__init__()
        self.settings = load_similarity_score_calc_settings()
        self.worker: FuncWorker | None = None
        self.result: ScoreResult | None = None

        root = QVBoxLayout(self)
        title = QLabel(TITLE + "（平均値・中央値・上位k%平均・代表ベクトル）")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        root.addWidget(title)
        note = QLabel(f"特徴量: {FEATURE_MODEL} / ランドマーク: {LANDMARK_MODEL}\n顔の採用基準: {ADOPT_TEXT}")
        note.setWordWrap(True)
        root.addWidget(note)

        self.gallery_edit = QLineEdit(self.settings["gallery_dir"])
        add_path_row(root, "比較対象フォルダ", self.gallery_edit, self._pick_gallery)

        root.addWidget(QLabel("同一人物の追跡ID情報（1 行 1 名。書式: (カメラID)|(動画ファイル)|(追跡ID)&(カメラID)|(動画ファイル)|(追跡ID)&…）"))
        self.groups_edit = QPlainTextEdit(self.settings["groups_text"])
        self.groups_edit.setPlaceholderText("例: Cam4|20260311114210.mp4|79&Cam3|20260311120205.mp4|29&Cam1|20260311122723.mp4|62")
        self.groups_edit.setMaximumHeight(80)
        root.addWidget(self.groups_edit)

        sbox = QGroupBox("検索元")
        sl = QVBoxLayout(sbox)
        mrow = QHBoxLayout()
        self.rb_track = QRadioButton("追跡ID")
        self.rb_image = QRadioButton("顔画像（1 枚）")
        grp = QButtonGroup(self)
        for rb in (self.rb_track, self.rb_image):
            grp.addButton(rb)
            mrow.addWidget(rb)
        mrow.addStretch()
        sl.addLayout(mrow)
        self.track_edit = QLineEdit(self.settings["source_track"])
        self.track_edit.setPlaceholderText("(カメラID)|(動画ファイル)|(追跡ID)　上の一覧で検索元と同じ行の追跡IDが同一人物（赤）になる")
        r1 = QHBoxLayout()
        r1.addWidget(fixed_label("追跡ID"))
        r1.addWidget(self.track_edit, 1)
        sl.addLayout(r1)
        self.cb_all = QCheckBox("検索元と同じ行（同一人物）の追跡IDをすべて検索元にする（検索元ごとに縦に並べる）")
        self.cb_all.setChecked(bool(self.settings["all_sources"]))
        sl.addWidget(self.cb_all)
        self.image_edit = QLineEdit(self.settings["source_image"])
        add_path_row(sl, "顔画像", self.image_edit, self._pick_image)
        self.same_edit = QLineEdit(self.settings["same_line"])
        self.same_edit.setPlaceholderText("画像のとき、同一人物となるはずの追跡ID（1 行）: (カメラID)|(動画ファイル)|(追跡ID)&…")
        r2 = QHBoxLayout()
        r2.addWidget(fixed_label("同一人物の追跡ID"))
        r2.addWidget(self.same_edit, 1)
        sl.addLayout(r2)
        root.addWidget(sbox)
        (self.rb_image if self.settings["source_mode"] == "image" else self.rb_track).setChecked(True)
        self.rb_track.toggled.connect(self._update_enabled)
        self._update_enabled()

        prow = QHBoxLayout()
        prow.addWidget(QLabel("上位k%平均の k"))
        self.k_spin = QDoubleSpinBox()
        self.k_spin.setRange(0.1, 100.0)
        self.k_spin.setDecimals(1)
        self.k_spin.setSuffix(" %")
        self.k_spin.setValue(float(self.settings["topk_pct"]))
        prow.addWidget(self.k_spin)
        prow.addSpacing(16)
        prow.addWidget(QLabel("代表ベクトルのマージ単位"))
        self.merge_spin = QDoubleSpinBox()
        self.merge_spin.setRange(0.1, 3600.0)
        self.merge_spin.setDecimals(1)
        self.merge_spin.setSingleStep(0.5)
        self.merge_spin.setSuffix(" 秒")
        self.merge_spin.setValue(float(self.settings["merge_sec"]))
        prow.addWidget(self.merge_spin)
        prow.addSpacing(16)
        prow.addWidget(QLabel("顔の高さの閾値: 20 / 40 / 60px を超える画像（検索元・同一人物・他人のすべてに当てる）"))
        prow.addStretch()
        root.addLayout(prow)

        row = QHBoxLayout()
        self.btn_calc = QPushButton("算出")
        self.btn_back = QPushButton("戻る")
        self.status = QLabel("")
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.btn_calc)
        row.addWidget(self.btn_back)
        row.addWidget(self.status, 1)
        root.addLayout(row)
        self.btn_calc.clicked.connect(self._calc)
        self.btn_back.clicked.connect(self.back_requested.emit)

        rbox = QGroupBox("算出結果（分布図と同一人物の順位。Excel は類似スコアレポート出力で出す）")
        rl = QVBoxLayout(rbox)
        crow = QHBoxLayout()
        self.src_combo, self.th_combo, self.method_combo = QComboBox(), QComboBox(), QComboBox()
        for label, cb in (("検索元", self.src_combo), ("閾値", self.th_combo), ("方法", self.method_combo)):
            crow.addWidget(QLabel(label))
            crow.addWidget(cb, 2 if cb is self.src_combo else 1)
        for m in CHART_METHODS:
            self.method_combo.addItem(METHODS[m], m)
        crow.addStretch()
        rl.addLayout(crow)
        self.figure = FigureView(300)
        rl.addWidget(self.figure, 3)
        self.table = QTableWidget(0, 1 + len(METHODS))
        self.table.setHorizontalHeaderLabels(["同一人物の追跡ID"] + [f"{METHODS[m]}\nスコア（順位・差）" for m in METHODS])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMaximumHeight(150)
        rl.addWidget(self.table, 1)
        root.addWidget(rbox, 4)
        for cb in (self.src_combo, self.th_combo, self.method_combo):
            cb.currentIndexChanged.connect(self._show)

    # ---- 入力 ----
    def _pick_gallery(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "比較対象フォルダを選択", self.gallery_edit.text())
        if d:
            self.gallery_edit.setText(d)

    def _pick_image(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "検索元の顔画像を選択", self.image_edit.text() or self.gallery_edit.text(),
                                           "顔画像 (*_face.jpg)")
        if f:
            self.image_edit.setText(f)

    def _update_enabled(self) -> None:
        t = self.rb_track.isChecked()
        self.track_edit.setEnabled(t)
        self.cb_all.setEnabled(t)
        self.image_edit.setEnabled(not t)
        self.same_edit.setEnabled(not t)

    # ---- 算出 ----
    def _calc(self) -> None:
        d = self.gallery_edit.text().strip()
        if not d or not Path(d).is_dir():
            QMessageBox.warning(self, TITLE, "比較対象フォルダを指定してください。")
            return
        image_mode = self.rb_image.isChecked()
        try:
            groups = parse_groups(self.groups_edit.toPlainText())
            if image_mode:
                if not Path(self.image_edit.text()).is_file():
                    raise ValueError("検索元の顔画像が見つかりません")
                src = Path(self.image_edit.text())
                same = parse_group(self.same_edit.text()) if self.same_edit.text().strip() else []
            else:
                keys = parse_group(self.track_edit.text())
                if len(keys) > 1:
                    raise ValueError("検索元の追跡IDは 1 つだけ書いてください（同一人物の追跡IDは上の一覧に書き、"
                                     "全員を検索元にするときは「検索元と同じ行の追跡IDをすべて検索元にする」をオンにする）")
                src, same = keys[0], []
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        k, merge_sec, all_sources = self.k_spin.value(), self.merge_spin.value(), self.cb_all.isChecked() and not image_mode
        self.settings.update(gallery_dir=d, groups_text=self.groups_edit.toPlainText(), source_mode="image" if image_mode else "track",
                             source_track=self.track_edit.text(), source_image=self.image_edit.text(), same_line=self.same_edit.text(),
                             all_sources=self.cb_all.isChecked(), topk_pct=k, merge_sec=merge_sec)
        save_similarity_score_calc_settings(self.settings)

        def work(progress):
            return run_score_calc(d, src, groups, same, all_sources, k, merge_sec, progress)

        for b in (self.btn_calc, self.btn_back):
            b.setEnabled(False)
        self.worker = FuncWorker(work)
        self.worker.progress.connect(self.status.setText)
        self.worker.result.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_thread_finished)
        self.worker.start()

    def _on_thread_finished(self) -> None:
        """スレッドが終わってから参照を捨てる（結果の受け取り時点ではまだ run() から戻りきっていないことがある）。"""
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()

    def _finish(self) -> None:
        for b in (self.btn_calc, self.btn_back):
            b.setEnabled(True)

    def _on_done(self, r) -> None:
        self._finish()
        res, path = r
        self.result = res
        self.settings["last_result"] = str(path)
        save_similarity_score_calc_settings(self.settings)
        self.status.setText(f"保存しました: {path}")
        for cb in (self.src_combo, self.th_combo):
            cb.blockSignals(True)
            cb.clear()
        for s in res.sources:
            self.src_combo.addItem(s.label)
        for th in res.thresholds:
            self.th_combo.addItem(f"{th:g}px 超（総追跡ID数 {res.counts.get(f'{th:g}', {}).get('tracks', 0):,}）")
        idx40 = next((i for i, th in enumerate(res.thresholds) if th == 40.0), 0)
        self.th_combo.setCurrentIndex(idx40)
        for cb in (self.src_combo, self.th_combo):
            cb.blockSignals(False)
        self._show()
        msg = f"算出結果を保存しました。\n{path}\n\n類似スコアレポート出力で Excel にできます。"
        if res.missing:
            msg += "\n\n比較対象フォルダに採用できる画像が無い追跡ID（同一人物に入れていない）:\n" + "\n".join(res.missing)
        QMessageBox.information(self, TITLE, msg)

    def _on_failed(self, msg: str) -> None:
        self._finish()
        self.status.setText("失敗しました")
        QMessageBox.critical(self, TITLE, f"エラーが発生しました:\n{msg}")

    # ---- 表示 ----
    def _show(self) -> None:
        res = self.result
        si, ti = self.src_combo.currentIndex(), self.th_combo.currentIndex()
        if res is None or si < 0 or ti < 0:
            return
        k = res.topk_pct
        self.figure.set_figure(preview_figure(res, si, ti, self.method_combo.currentData(), k))
        rows = same_rank_rows(res, si, ti, k)
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels(["同一人物の追跡ID"] + [f"{METHODS[m].replace('k%', f'{k:g}%')}\nスコア（順位・差）" for m in METHODS])
        for r, (label, vals) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(label))
            for j, m in enumerate(METHODS, 1):
                v = vals[m]
                text = "—" if v is None else (f"{v[0]:.3f}（{v[1]} 位・{v[2]:+.3f}）" if not math.isnan(v[2]) else f"{v[0]:.3f}")
                it = QTableWidgetItem(text)
                if v is not None and not math.isnan(v[2]):
                    it.setForeground(Qt.darkGreen if v[1] == 1 else Qt.red)
                self.table.setItem(r, j, it)
        self.table.resizeColumnsToContents()
