"""類似スコアレポート出力画面。

類似スコア算出画面が保存した算出結果（比較対象フォルダ\\similarity_score\\類似スコア算出_<日時>.npz）を読み、
分布図（平均値・中央値・上位k%平均・代表ベクトル）つきの Excel を出力する。処理本体は core/similarity_score/excel.py。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from ..core.common.settings import (
    load_similarity_score_calc_settings, load_similarity_score_report_settings, save_similarity_score_report_settings,
)
from ..core.similarity_score.excel import k_adjustable, report_filename, write_score_report
from ..core.similarity_score.result import ScoreResult, load_result
from .similarity_common import FuncWorker
from .widgets import add_path_row

TITLE = "類似スコアレポート出力"


class SimilarityScoreReportScreen(QWidget):
    back_requested = Signal()

    def __init__(self):
        super().__init__()
        self.settings = load_similarity_score_report_settings()
        self.worker: FuncWorker | None = None
        self.result: ScoreResult | None = None

        root = QVBoxLayout(self)
        title = QLabel(TITLE)
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        root.addWidget(title)
        root.addWidget(QLabel("類似スコア算出画面が保存した算出結果から、分布図（平均値・中央値・上位k%平均・代表ベクトル。"
                              "列 = 20 / 40 / 60px 超）つきの Excel を出力します。"))

        last = load_similarity_score_calc_settings().get("last_result", "")
        self.result_edit = QLineEdit(self.settings["result_path"] or last)
        add_path_row(root, "算出結果ファイル", self.result_edit, self._pick_result)
        self.result_edit.editingFinished.connect(self._load)
        btn_latest = QPushButton("算出画面で最後に保存したものにする")
        btn_latest.clicked.connect(lambda: (self.result_edit.setText(load_similarity_score_calc_settings().get("last_result", "")), self._load()))
        r = QHBoxLayout()
        r.addStretch()
        r.addWidget(btn_latest)
        root.addLayout(r)

        ibox = QGroupBox("算出結果の内容")
        il = QVBoxLayout(ibox)
        self.info = QLabel("（読み込んでいません）")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        il.addWidget(self.info)
        root.addWidget(ibox)

        krow = QHBoxLayout()
        krow.addWidget(QLabel("上位k%平均の k"))
        self.k_spin = QDoubleSpinBox()
        self.k_spin.setRange(0.1, 100.0)
        self.k_spin.setDecimals(1)
        self.k_spin.setSuffix(" %")
        self.k_spin.setValue(75.0)
        krow.addWidget(self.k_spin)
        self.k_note = QLabel("")
        krow.addWidget(self.k_note, 1)
        root.addLayout(krow)

        self.out_edit = QLineEdit(self.settings["output_dir"])
        self.out_edit.setPlaceholderText("空 = 比較対象フォルダ")
        add_path_row(root, "出力先フォルダ", self.out_edit, self._pick_out)

        row = QHBoxLayout()
        self.btn_run = QPushButton("レポート出力")
        self.btn_back = QPushButton("戻る")
        self.status = QLabel("")
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.btn_run)
        row.addWidget(self.btn_back)
        row.addWidget(self.status, 1)
        root.addLayout(row)
        root.addStretch()
        self.btn_run.clicked.connect(self._run)
        self.btn_back.clicked.connect(self.back_requested.emit)
        self._load(quiet=True)

    def _pick_result(self) -> None:
        start = self.result_edit.text() or str(Path.cwd())
        f, _ = QFileDialog.getOpenFileName(self, "算出結果ファイルを選択", start, "類似スコアの算出結果 (*.npz)")
        if f:
            self.result_edit.setText(f)
            self._load()

    def _pick_out(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "出力先フォルダを選択", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def _load(self, quiet: bool = False) -> None:
        p = self.result_edit.text().strip()
        if not p:
            return
        try:
            res = load_result(p)
        except ValueError as e:
            self.result = None
            self.info.setText(f"（{e}）")
            if not quiet:
                QMessageBox.warning(self, TITLE, str(e))
            return
        self.result = res
        k = float(self.settings["topk_pct"]) if self.settings.get("result_path") == p and float(self.settings["topk_pct"]) > 0 else res.topk_pct
        self.k_spin.setValue(k)
        counts = " / ".join(f"{th:g}px 超: 追跡ID {res.counts.get(f'{th:g}', {}).get('tracks', 0):,}" for th in res.thresholds)
        self.info.setText(f"算出日時: {res.created}\n比較対象フォルダ: {res.gallery_dir}\n検索元: "
                          + "、".join(s.label for s in res.sources)
                          + f"\n特徴量: {res.feature_model} / ランドマーク: {res.landmark_model}\n{counts}\n"
                          f"算出時の k: {res.topk_pct:g}% / 代表ベクトルのマージ単位: {res.merge_sec:g} 秒（マージ単位は算出画面で変える）")
        self.k_note.setText("Excel 上でも k（条件シートの B3）を書き換えられます" if k_adjustable(res) else
                            f"組の数 {res.total_pairs():,} が多すぎるので、Excel 上では k を変えられません（ここで指定した k で出力）")

    def _run(self) -> None:
        if self.result is None:
            self._load()
            if self.result is None:
                return
        res = self.result
        out_dir = Path(self.out_edit.text().strip() or res.gallery_dir)
        k = self.k_spin.value()
        result_path = self.result_edit.text().strip()
        self.settings.update(result_path=result_path, output_dir=self.out_edit.text().strip(), topk_pct=k)
        save_similarity_score_report_settings(self.settings)

        def work(progress):
            out = out_dir / report_filename()
            progress("Excel に出力中…（分布図が多いと数十秒かかる）")
            info = write_score_report(out, res, k, result_path)
            return out, info

        for b in (self.btn_run, self.btn_back):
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
        for b in (self.btn_run, self.btn_back):
            b.setEnabled(True)

    def _on_done(self, r) -> None:
        self._finish()
        out, info = r
        self.status.setText(f"完了: {out}")
        QMessageBox.information(self, TITLE, f"Excel を出力しました。\n{out}\n\n分布図 {info['charts']} 枚 / 一覧 {info['list_rows']:,} 行\n"
                                + ("上位k%平均の k は Excel の「条件」シートの B3 で変えられます。" if info["formula"]
                                   else "上位k%平均は指定した k で計算した値です（Excel 上では変えられません）。"))

    def _on_failed(self, msg: str) -> None:
        self._finish()
        self.status.setText("失敗しました")
        QMessageBox.critical(self, TITLE, f"エラーが発生しました:\n{msg}")
