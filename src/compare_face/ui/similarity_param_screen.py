"""類似確率パラメータ算出画面（確率パラメータ類推フェーズ）。

同一人物の追跡ID情報から同一人物 / 別人の追跡ID組合せを作って確認し、画像ペアの類似度から Beta 分布のパラメータを推定して
ini に出力する（類似確率レポート出力画面が読む）。処理本体は core/similarity_prob/。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDoubleSpinBox, QFileDialog, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox,
    QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core.common.settings import load_similarity_param_settings, save_similarity_param_settings
from ..core.similarity_prob.beta import default_prior
from ..core.similarity_prob.chart import beta_chart
from ..core.similarity_prob.compute import FEATURE_MODEL, LANDMARK_MODEL
from ..core.similarity_prob.pairs import PairItem, required_diff_image_pairs, same_pairs, suggest_diff_pairs
from ..core.similarity_prob.param_run import ParamResult, run_param_calc
from ..core.similarity_prob.spec import TrackIndex, TrackKey, parse_group, parse_groups
from .similarity_common import FigureView, FuncWorker, TrackImagesView
from .widgets import add_path_row

TITLE = "類似確率パラメータ算出"
COLS = ["種別", "追跡ID A", "追跡ID B", "画像ペア数", "備考"]


class SimilarityParamScreen(QWidget):
    back_requested = Signal()

    def __init__(self):
        super().__init__()
        self.settings = load_similarity_param_settings()
        self.worker: FuncWorker | None = None
        self.index: TrackIndex | None = None
        self.items: list[PairItem] = []
        self._seed = 0

        root = QVBoxLayout(self)
        title = QLabel(TITLE)
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        root.addWidget(title)
        root.addWidget(QLabel(f"特徴量: {FEATURE_MODEL} / ランドマーク: {LANDMARK_MODEL}"
                              "\n顔の採用条件: 骨格ルール・肩の逆転 < 0.10・顔の高さ 40px 以上（追跡IDフォルダの json を参照）"))

        self.gallery_edit = QLineEdit(self.settings["gallery_dir"])
        self.gallery_edit.textChanged.connect(self._invalidate_index)
        add_path_row(root, "比較対象フォルダ", self.gallery_edit, self._pick_gallery)

        root.addWidget(QLabel("同一人物の追跡ID情報（1 行 1 名。書式: (カメラID)|(動画ファイル)|(追跡ID)&(カメラID)|(動画ファイル)|(追跡ID)&…）"))
        self.groups_edit = QPlainTextEdit(self.settings["groups_text"])
        self.groups_edit.setPlaceholderText("例: Cam4|20260311114210.mp4|41&Cam1|20260311113522.mp4|295&Cam4|20260311123210.mp4|58")
        self.groups_edit.setMaximumHeight(110)
        root.addWidget(self.groups_edit)

        bar = QHBoxLayout()
        self.btn_suggest = QPushButton("組合せを提案")
        self.btn_more = QPushButton("別人の組合せを追加提案")
        self.btn_add = QPushButton("別人の組合せを手で追加...")
        self.btn_toggle = QPushButton("選択行の同一/別人を切替")
        self.btn_del = QPushButton("選択行を削除")
        for b in (self.btn_suggest, self.btn_more, self.btn_add, self.btn_toggle, self.btn_del):
            bar.addWidget(b)
        bar.addStretch()
        root.addLayout(bar)
        self.btn_suggest.clicked.connect(self._suggest)
        self.btn_more.clicked.connect(self._suggest_more)
        self.btn_add.clicked.connect(self._add_diff)
        self.btn_toggle.clicked.connect(self._toggle)
        self.btn_del.clicked.connect(self._delete)

        self.summary = QLabel("")
        root.addWidget(self.summary)

        split = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._show_images)
        split.addWidget(self.table)
        imgs = QWidget()
        il = QVBoxLayout(imgs)
        il.setContentsMargins(0, 0, 0, 0)
        self.view_a, self.view_b = TrackImagesView("追跡ID A"), TrackImagesView("追跡ID B")
        il.addWidget(self.view_a)
        il.addWidget(self.view_b)
        split.addWidget(imgs)
        split.setSizes([180, 420])
        root.addWidget(split, 3)

        prior_row = QHBoxLayout()
        self.cb_auto = QCheckBox("事前確率を「同一：別人の追跡ID組合せ数比」にする")
        self.cb_auto.setChecked(bool(self.settings["auto_prior"]))
        self.cb_auto.toggled.connect(self._update_prior)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.0001, 0.9999)
        self.spin.setDecimals(4)
        self.spin.setSingleStep(0.05)
        self.spin.setValue(float(self.settings["prior"]))
        prior_row.addWidget(self.cb_auto)
        prior_row.addWidget(QLabel("事前確率"))
        prior_row.addWidget(self.spin)
        prior_row.addStretch()
        root.addLayout(prior_row)

        res = QGroupBox("算出結果")
        rl = QVBoxLayout(res)
        self.result_label = QLabel("（未算出）")
        self.result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rl.addWidget(self.result_label)
        self.figure = FigureView(280)
        rl.addWidget(self.figure)
        root.addWidget(res, 2)

        row = QHBoxLayout()
        self.btn_calc = QPushButton("パラメータ算出")
        self.btn_back = QPushButton("戻る")
        self.status = QLabel("")
        row.addWidget(self.btn_calc)
        row.addWidget(self.btn_back)
        row.addWidget(self.status, 1)
        root.addLayout(row)
        self.btn_calc.clicked.connect(self._calc)
        self.btn_back.clicked.connect(self.back_requested.emit)
        self._update_prior()

    # ---- 入力 ----
    def _pick_gallery(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "比較対象フォルダを選択", self.gallery_edit.text())
        if d:
            self.gallery_edit.setText(d)

    def _invalidate_index(self) -> None:
        self.index = None

    def _save(self) -> None:
        self.settings.update(gallery_dir=self.gallery_edit.text(), groups_text=self.groups_edit.toPlainText(),
                             auto_prior=self.cb_auto.isChecked(), prior=self.spin.value())
        save_similarity_param_settings(self.settings)

    def _parse_inputs(self):
        d = self.gallery_edit.text().strip()
        if not d or not Path(d).is_dir():
            raise ValueError("比較対象フォルダを指定してください")
        groups = parse_groups(self.groups_edit.toPlainText())
        if not groups:
            raise ValueError("同一人物の追跡ID情報を入力してください")
        return d, groups

    def _set_busy(self, busy: bool, msg: str = "") -> None:
        for b in (self.btn_suggest, self.btn_more, self.btn_add, self.btn_toggle, self.btn_del, self.btn_calc, self.btn_back):
            b.setEnabled(not busy)
        if msg:
            self.status.setText(msg)

    def _run(self, fn, done) -> None:
        self._set_busy(True, "処理中…")
        self._done = done
        self.worker = FuncWorker(fn)
        self.worker.progress.connect(self.status.setText)
        self.worker.result.connect(self._on_result)      # QObject のメソッドに繋ぐ（GUI スレッドで実行される）
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_result(self, r) -> None:
        self._set_busy(False)
        self._done(r)

    def _on_failed(self, msg: str) -> None:
        self._set_busy(False, "失敗しました")
        QMessageBox.critical(self, TITLE, f"エラーが発生しました:\n{msg}")

    def _ensure_index(self, progress) -> TrackIndex:
        if self.index is None:
            progress("比較対象フォルダを走査中…")
            self.index = TrackIndex(self.gallery_edit.text().strip())
        return self.index

    # ---- 組合せ ----
    def _suggest(self) -> None:
        try:
            _, groups = self._parse_inputs()
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        self._save()
        self._seed = 0

        def work(progress):
            idx = self._ensure_index(progress)
            missing = [k.label() for g in groups for k in g if not idx.entries_of(k)]
            same = same_pairs(idx, groups)
            if not same:
                raise ValueError("同一人物の組合せを作れません（指定した追跡IDに採用できる顔画像が 2 件以上ありません）")
            target = required_diff_image_pairs(sum(p.n_images for p in same))
            return same + suggest_diff_pairs(idx, groups, target, self._seed), missing, target

        def done(r):
            self.items, missing, target = r
            self._refresh(f"別人の画像ペア数の目標 {target}" + (f" / 採用できる画像が無い追跡ID: {', '.join(missing)}" if missing else ""))

        self._run(work, done)

    def _suggest_more(self) -> None:
        if not self.items:
            QMessageBox.information(self, TITLE, "先に「組合せを提案」を押してください。")
            return
        _, groups = self._parse_inputs()
        self._seed += 1
        exist = {i.key for i in self.items}
        have = sum(i.n_images for i in self.items if not i.same)

        def work(progress):
            idx = self._ensure_index(progress)
            more = [p for p in suggest_diff_pairs(idx, groups, have + 200, self._seed) if p.key not in exist]
            return more

        def done(more):
            if not more:
                QMessageBox.information(self, TITLE, "追加できる別人の組合せがありません。")
                return
            self.items += more
            self._refresh(f"別人の組合せを {len(more)} 件追加")

        self._run(work, done)

    def _add_diff(self) -> None:
        text, ok = QInputDialog.getText(self, TITLE, "別人の追跡ID 2 件を「&」でつないで入力\n(カメラID)|(動画ファイル)|(追跡ID)&(カメラID)|(動画ファイル)|(追跡ID)")
        if not ok or not text.strip():
            return
        try:
            ks = parse_group(text)
            if len(ks) != 2:
                raise ValueError("追跡ID は 2 件指定してください")
            idx = self.index or TrackIndex(self.gallery_edit.text().strip())
            self.index = idx
            a, b = (idx.canonical(k) or k for k in ks)
            n = len(idx.entries_of(a)) * len(idx.entries_of(b))
            if n == 0:
                raise ValueError("採用できる顔画像が無い追跡IDがあります")
            p = PairItem(a, b, False, n, True)
            if any(i.key == p.key for i in self.items):
                raise ValueError("すでに一覧にあります")
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        self.items.append(p)
        self._refresh("別人の組合せを追加")

    def _selected(self) -> int:
        r = self.table.currentRow()
        return r if 0 <= r < len(self.items) else -1

    def _toggle(self) -> None:
        r = self._selected()
        if r >= 0:
            self.items[r].same = not self.items[r].same
            self.items[r].user_added = True
            self._refresh(select=r)

    def _delete(self) -> None:
        r = self._selected()
        if r >= 0:
            del self.items[r]
            self._refresh(select=min(r, len(self.items) - 1))

    def _refresh(self, note: str = "", select: int = -1) -> None:
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(self.items):
            vals = ["同一" if it.same else "別人", it.a.label(), it.b.label(), str(it.n_images), "手動変更・追加" if it.user_added else ""]
            for c, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                if it.same:
                    cell.setForeground(Qt.red)
                self.table.setItem(r, c, cell)
        self.table.resizeColumnsToContents()
        ns = sum(1 for i in self.items if i.same)
        ps = sum(i.n_images for i in self.items if i.same)
        pd_ = sum(i.n_images for i in self.items if not i.same)
        self.summary.setText(f"同一 {ns} 組合せ（画像ペア {ps}）/ 別人 {len(self.items) - ns} 組合せ（画像ペア {pd_}）"
                             f"/ 別人の画像ペア数の目標 {required_diff_image_pairs(ps)}" + (f"　{note}" if note else ""))
        self._update_prior()
        if select >= 0:
            self.table.selectRow(select)

    def _update_prior(self) -> None:
        auto = self.cb_auto.isChecked()
        self.spin.setEnabled(not auto)
        if auto:
            ns = sum(1 for i in self.items if i.same)
            self.spin.setValue(min(max(default_prior(ns, len(self.items) - ns), 0.0001), 0.9999))

    def _show_images(self) -> None:
        r = self._selected()
        if r < 0:
            self.view_a.show_track(None, None)
            self.view_b.show_track(None, None)
            return
        it = self.items[r]
        self.view_a.show_track(self.index, it.a)
        self.view_b.show_track(self.index, it.b)

    # ---- パラメータ算出 ----
    def _calc(self) -> None:
        try:
            d, groups = self._parse_inputs()
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        if not self.items:
            QMessageBox.warning(self, TITLE, "組合せがありません。「組合せを提案」を押してください。")
            return
        self._save()
        items = list(self.items)
        prior = None if self.cb_auto.isChecked() else self.spin.value()

        def work(progress):
            return run_param_calc(d, items, groups, prior, progress, index=self.index)

        self._run(work, self._on_done)

    def _on_done(self, r: ParamResult) -> None:
        p = r.params
        self.status.setText(f"完了: {r.ini_path}")
        self.result_label.setText(
            f"同一人物: Beta(α={p.same.alpha:.4f}, β={p.same.beta:.4f})  類似度 平均 {p.same.mean:.4f} / 標準偏差 {p.same.std:.4f} / 画像ペア {p.same.n} 件（{r.n_same_pairs} 組合せ）\n"
            f"別人: Beta(α={p.diff.alpha:.4f}, β={p.diff.beta:.4f})  類似度 平均 {p.diff.mean:.4f} / 標準偏差 {p.diff.std:.4f} / 画像ペア {p.diff.n} 件（{r.n_diff_pairs} 組合せ）\n"
            f"事前確率 {p.prior:.4f}　出力: {r.ini_path}")
        self.figure.set_figure(beta_chart(p.same, p.diff, r.sims_same, r.sims_diff, p.prior))
        QMessageBox.information(self, TITLE, f"パラメータを算出し ini に出力しました。\n{r.ini_path}")
