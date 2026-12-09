"""類似確率レポート出力画面（確率レポート出力フェーズ）。

類似確率パラメータ算出画面が出力した ini（比較対象フォルダ直下の similarity_prob_params.ini）を読み、比較元（追跡ID または顔画像）と
比較対象フォルダの各追跡IDの類似確率をカメラごと + 全体のチャートにして Excel に出力する。処理本体は core/similarity_prob/report.py。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup, QDoubleSpinBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton,
    QRadioButton, QVBoxLayout, QWidget,
)

from ..core.common.settings import load_similarity_report_settings, save_similarity_report_settings
from ..core.similarity_prob.chart import beta_chart
from ..core.similarity_prob.ini_io import ProbParams, default_ini_path, read_ini
from ..core.similarity_prob.report import METHOD_MEAN_PROB, METHOD_MEAN_SIM, MODEL_BETA, MODEL_LOGISTIC, run_similarity_report
from ..core.similarity_prob.spec import TrackKey, format_group, parse_group
from .similarity_common import FigureView, FuncWorker
from .widgets import add_path_row, fixed_label

TITLE = "類似確率レポート出力"


class SimilarityReportScreen(QWidget):
    back_requested = Signal()

    def __init__(self):
        super().__init__()
        self.settings = load_similarity_report_settings()
        self.worker: FuncWorker | None = None
        self.params: ProbParams | None = None
        self.groups: list[list[TrackKey]] = []

        root = QVBoxLayout(self)
        title = QLabel(TITLE)
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        root.addWidget(title)

        self.gallery_edit = QLineEdit(self.settings["gallery_dir"])
        add_path_row(root, "比較対象フォルダ", self.gallery_edit, self._pick_gallery)
        self.gallery_edit.editingFinished.connect(self._load_ini)

        # パラメータ
        pbox = QGroupBox("パラメータ（類似確率パラメータ算出画面が出力した ini）")
        pl = QVBoxLayout(pbox)
        self.param_label = QLabel("（ini を読み込んでいません）")
        pl.addWidget(self.param_label)
        row = QHBoxLayout()
        row.addWidget(QLabel("事前確率"))
        self.prior_spin = QDoubleSpinBox()
        self.prior_spin.setRange(0.0001, 0.9999)
        self.prior_spin.setDecimals(4)
        self.prior_spin.setSingleStep(0.05)
        self.prior_spin.setValue(0.5)
        row.addWidget(self.prior_spin)
        btn_reload = QPushButton("ini を再読込")
        btn_reload.clicked.connect(self._load_ini)
        row.addWidget(btn_reload)
        row.addStretch()
        pl.addLayout(row)
        self.figure = FigureView(240)
        pl.addWidget(self.figure)
        root.addWidget(pbox, 2)

        # 類似度 → 確率のモデル（Beta とロジスティック回帰を切り替えて比べる。一覧シートには両方の確率を出す）
        obox = QGroupBox("類似度 → 確率のモデル（Excel の「一覧」シートには両方の確率を出力）")
        ol = QVBoxLayout(obox)
        self.rb_beta = QRadioButton("Beta 分布の尤度比")
        self.rb_logistic = QRadioButton("ロジスティック回帰（類似度のみ）")
        ogrp = QButtonGroup(self)
        for rb in (self.rb_beta, self.rb_logistic):
            ogrp.addButton(rb)
            ol.addWidget(rb)
        (self.rb_logistic if self.settings["model"] == MODEL_LOGISTIC else self.rb_beta).setChecked(True)
        root.addWidget(obox)

        # 確率の算出方法
        mbox = QGroupBox("追跡ID単位の確率の算出方法")
        ml = QVBoxLayout(mbox)
        self.rb_mean_sim = QRadioButton("コサイン類似度の平均をもとに、追跡IDの組合せ単位の確率を算出")
        self.rb_mean_prob = QRadioButton("コサイン類似度（画像ペア）ごとに確率を算出し、追跡IDの組合せ単位で確率を合成（確率の平均）")
        mgrp = QButtonGroup(self)
        for rb in (self.rb_mean_sim, self.rb_mean_prob):
            mgrp.addButton(rb)
            ml.addWidget(rb)
        (self.rb_mean_prob if self.settings["method"] == METHOD_MEAN_PROB else self.rb_mean_sim).setChecked(True)
        root.addWidget(mbox)

        # 同一人物の追跡ID情報
        gbox = QGroupBox("同一人物の追跡ID情報（レポート出力時に ini へ書き込み、次回起動時の既定にする）")
        gl = QVBoxLayout(gbox)
        self.group_list = QListWidget()
        self.group_list.setMaximumHeight(120)
        gl.addWidget(self.group_list)
        row = QHBoxLayout()
        self.group_edit = QLineEdit()
        self.group_edit.setPlaceholderText("Cam4|20260311114210.mp4|41&Cam1|20260311113522.mp4|295")
        btn_add = QPushButton("追加")
        btn_del = QPushButton("選択行を削除")
        btn_add.clicked.connect(self._add_group)
        btn_del.clicked.connect(self._del_group)
        row.addWidget(self.group_edit, 1)
        row.addWidget(btn_add)
        row.addWidget(btn_del)
        gl.addLayout(row)
        root.addWidget(gbox)

        # 比較元
        sbox = QGroupBox("比較元")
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
        self.track_edit.setPlaceholderText("(カメラID)|(動画ファイル)|(追跡ID)　同一人物は上の一覧の同じ行の追跡IDが赤で出る")
        r1 = QHBoxLayout()
        r1.addWidget(fixed_label("追跡ID"))
        r1.addWidget(self.track_edit, 1)
        sl.addLayout(r1)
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

        row = QHBoxLayout()
        self.btn_run = QPushButton("レポート出力")
        self.btn_back = QPushButton("戻る")
        self.status = QLabel("")
        row.addWidget(self.btn_run)
        row.addWidget(self.btn_back)
        row.addWidget(self.status, 1)
        root.addLayout(row)
        self.btn_run.clicked.connect(self._run)
        self.btn_back.clicked.connect(self.back_requested.emit)
        self._load_ini(quiet=True)

    # ---- 入力 ----
    def _pick_gallery(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "比較対象フォルダを選択", self.gallery_edit.text())
        if d:
            self.gallery_edit.setText(d)
            self._load_ini()

    def _pick_image(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "比較元の顔画像を選択", self.image_edit.text() or self.gallery_edit.text(),
                                           "顔画像 (*_face.jpg);;画像 (*.jpg *.png)")
        if f:
            self.image_edit.setText(f)

    def _update_enabled(self) -> None:
        t = self.rb_track.isChecked()
        self.track_edit.setEnabled(t)
        self.image_edit.setEnabled(not t)
        self.same_edit.setEnabled(not t)

    # ---- ini ----
    def _load_ini(self, quiet: bool = False) -> None:
        d = self.gallery_edit.text().strip()
        if not d:
            return
        try:
            self.params = read_ini(default_ini_path(d))
        except ValueError as e:
            self.params = None
            self.param_label.setText(f"（{e}）")
            self.figure.clear()
            if not quiet:
                QMessageBox.warning(self, TITLE, str(e))
            return
        p = self.params
        self.rb_logistic.setEnabled(p.logistic is not None)      # 古い ini（ロジスティック回帰なし）は Beta のみ
        if p.logistic is None:
            self.rb_beta.setChecked(True)
        self.groups = [list(g) for g in p.groups]
        self.prior_spin.setValue(min(max(p.prior, 0.0001), 0.9999))
        self.param_label.setText(
            f"同一人物: Beta(α={p.same.alpha:.4f}, β={p.same.beta:.4f})  類似度 平均 {p.same.mean:.4f} / 標準偏差 {p.same.std:.4f} / 画像ペア {p.same.n} 件\n"
            f"別人: Beta(α={p.diff.alpha:.4f}, β={p.diff.beta:.4f})  類似度 平均 {p.diff.mean:.4f} / 標準偏差 {p.diff.std:.4f} / 画像ペア {p.diff.n} 件\n"
            + (f"ロジスティック回帰: logit P = {p.logistic.w:.4f}·s {p.logistic.b:+.4f}（画像ペア 同一 {p.logistic.n_same} / 別人 {p.logistic.n_diff}、"
               f"学習時の事前確率 {p.logistic.prior_train:.4f}）\n" if p.logistic is not None else
               "ロジスティック回帰: （ini に無い。パラメータ算出画面で算出し直すと使えます）\n")
            + f"特徴量: {p.feature_model} / ランドマーク: {p.landmark_model}")
        self.figure.set_figure(beta_chart(p.same, p.diff, [], [], self.prior_spin.value(), p.logistic))
        self._refresh_groups()

    def _refresh_groups(self) -> None:
        self.group_list.clear()
        for g in self.groups:
            self.group_list.addItem(format_group(g))

    def _add_group(self) -> None:
        try:
            g = parse_group(self.group_edit.text())
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        self.groups.append(g)
        self.group_edit.clear()
        self._refresh_groups()

    def _del_group(self) -> None:
        r = self.group_list.currentRow()
        if r >= 0:
            del self.groups[r]
            self._refresh_groups()

    # ---- レポート出力 ----
    def _run(self) -> None:
        d = self.gallery_edit.text().strip()
        if not d or not Path(d).is_dir():
            QMessageBox.warning(self, TITLE, "比較対象フォルダを指定してください。")
            return
        if self.params is None:
            self._load_ini()
            if self.params is None:
                return
        image_mode = self.rb_image.isChecked()
        try:
            if image_mode:
                if not Path(self.image_edit.text()).is_file():
                    raise ValueError("比較元の顔画像が見つかりません")
                src, same_line = Path(self.image_edit.text()), self.same_edit.text()
                if same_line.strip():
                    parse_group(same_line)
            else:
                src, same_line = parse_group(self.track_edit.text())[0], ""
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        self.settings.update(gallery_dir=d, source_mode="image" if image_mode else "track", source_track=self.track_edit.text(),
                             source_image=self.image_edit.text(), same_line=self.same_edit.text(),
                             method=METHOD_MEAN_PROB if self.rb_mean_prob.isChecked() else METHOD_MEAN_SIM,
                             model=MODEL_LOGISTIC if self.rb_logistic.isChecked() else MODEL_BETA)
        save_similarity_report_settings(self.settings)
        params, groups, prior = self.params, [list(g) for g in self.groups], self.prior_spin.value()
        method, model = self.settings["method"], self.settings["model"]

        def work(progress):
            return run_similarity_report(d, src, params, groups, same_line, prior, progress, method=method, model=model)

        for b in (self.btn_run, self.btn_back):
            b.setEnabled(False)
        self.worker = FuncWorker(work)
        self.worker.progress.connect(self.status.setText)
        self.worker.result.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _finish(self) -> None:
        self.worker = None
        for b in (self.btn_run, self.btn_back):
            b.setEnabled(True)

    def _on_done(self, r) -> None:
        self._finish()
        out, stats, _ = r
        al = stats.get("全カメラ", {})
        self.status.setText(f"完了: {out}")
        QMessageBox.information(self, TITLE, f"Excel を出力しました。\n{out}\n\n"
                                f"全カメラ: 最高 {al.get('max', 0):.3f} / 最低 {al.get('min', 0):.3f} / 平均 {al.get('mean', 0):.3f} / 中央値 {al.get('median', 0):.3f}")

    def _on_failed(self, msg: str) -> None:
        self._finish()
        self.status.setText("失敗しました")
        QMessageBox.critical(self, TITLE, f"エラーが発生しました:\n{msg}")
