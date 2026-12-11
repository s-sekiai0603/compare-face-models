"""類似スコアレポート出力画面。

類似スコア算出画面が保存した算出結果（比較対象フォルダ\\similarity_score\\類似スコア算出_<日時>.npz）を読み、
分布図つきの Excel を出力する。単位を選ぶ: 追跡ID単位（最大値・平均値・中央値・上位k%平均・代表ベクトル。core/similarity_score/excel.py）/
画像ペア単位（画像ペア 1 組ずつの類似度。core/similarity_score/excel_pairs.py）。類似確率と同じく、検索元ごとに別のファイルにする
（core/similarity_score/batch.py）。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton,
    QVBoxLayout, QWidget,
)

from ..core.common.settings import (
    load_similarity_score_calc_settings, load_similarity_score_report_settings, save_similarity_score_report_settings,
)
from ..core.similarity_score.batch import write_reports
from ..core.similarity_score.excel import k_adjustable
from ..core.similarity_score.excel_pairs import MAX_LIST_ROWS
from ..core.similarity_score.result import ScoreResult, load_result
from ..core.similarity_score.scores import check_topk_pcts
from .similarity_common import FuncWorker
from .similarity_score_calc_screen import k_values, make_k_spins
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
        root.addWidget(QLabel("類似スコア算出画面が保存した算出結果から、分布図つきの Excel を出力します。"
                              "単位（追跡ID / 画像ペア）を選べます（同じ算出結果から両方出せます）。"))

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

        urow = QHBoxLayout()
        urow.addWidget(QLabel("単位"))
        self.rb_track = QRadioButton("追跡ID単位（検索元 × 検索先の追跡IDごとに、最大値・平均値・中央値・上位k%平均・代表ベクトルにまとめる）")
        self.rb_pair = QRadioButton("画像ペア単位（検索元の画像 1 枚 × 検索先の画像 1 枚の組を 1 つずつ。まとめない）")
        self.unit_group = QButtonGroup(self)
        ul = QVBoxLayout()
        for rb in (self.rb_track, self.rb_pair):
            self.unit_group.addButton(rb)
            ul.addWidget(rb)
        urow.addLayout(ul, 1)
        root.addLayout(urow)
        (self.rb_pair if self.settings.get("unit") == "pair" else self.rb_track).setChecked(True)
        self.rb_track.toggled.connect(self._update_unit)
        self.unit_note = QLabel("")
        self.unit_note.setWordWrap(True)
        root.addWidget(self.unit_note)

        krow = QHBoxLayout()
        self.k_spins = make_k_spins(krow, None)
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
        self._update_unit()

    def _update_unit(self) -> None:
        """単位に合わせて k の入力と注記を切り替える（画像ペア単位は組をまとめないので k を使わない）。"""
        res = self.result
        pair_ok = res is None or res.has_pairs
        self.rb_pair.setEnabled(pair_ok)
        if not pair_ok and self.rb_pair.isChecked():
            self.rb_track.setChecked(True)
        pair = self.rb_pair.isChecked()
        for sp in self.k_spins:
            sp.setEnabled(not pair)
        self.k_note.setVisible(not pair)
        if res is None:
            self.unit_note.setText("")
        elif not res.has_pairs:
            self.unit_note.setText("この算出結果は以前の版なので、画像ペア単位では出せません（類似スコア算出で算出し直すと出せます）。")
        elif pair:
            n = max(res.subset(si).total_image_pairs() for si in range(len(res.sources)))
            self.unit_note.setText(f"検索元ごとに 1 ファイル（{len(res.sources)} ファイル）。画像ペアは 1 ファイル最大 {n:,} 組（一覧の行数）。"
                                   + ("" if n <= MAX_LIST_ROWS else f"Excel の 1 シート（{MAX_LIST_ROWS:,} 行）に収まらない検索元は出せません。"))
        else:
            self.unit_note.setText(f"検索元ごとに 1 ファイル（{len(res.sources)} ファイル）。")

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
            self._update_unit()            # 前に読んだ算出結果の注記を残さない
            if not quiet:
                QMessageBox.warning(self, TITLE, str(e))
            return
        self.result = res
        ks = res.topk_pcts                     # 同じ算出結果で前に出力したときの k があればそれ、無ければ算出時の k
        if self.settings.get("result_path") == p:
            try:
                ks = check_topk_pcts(self.settings.get("topk_pcts") or ())
            except (TypeError, ValueError):
                pass
        for sp, k in zip(self.k_spins, ks):
            sp.setValue(float(k))
        counts = " / ".join(f"{res.th_text(th)}: 追跡ID {res.counts.get(f'{th:g}', {}).get('tracks', 0):,}" for th in res.thresholds)
        self._update_unit()
        self.info.setText(f"算出日時: {res.created}\n比較対象フォルダ: {res.gallery_dir}\n検索元: "
                          + "、".join(s.label for s in res.sources)
                          + f"\n特徴量: {res.feature_model} / ランドマーク: {res.landmark_model}\n{counts}\n"
                          + (f"検索先: {res.target_text}\n" if res.target_text else "")
                          + (f"顔の縦横比率: {res.min_aspect:g} 未満の顔画像は使わない\n" if res.min_aspect is not None else "") +
                          f"算出時の k: {' / '.join(f'{k:g}' for k in res.topk_pcts)}% / "
                          f"代表ベクトルのマージ単位: {res.merge_sec:g} 秒（マージ単位は算出画面で変える）")
        subs = [res.subset(si) for si in range(len(res.sources))]       # 検索元ごとのファイル
        big = [s.sources[0].label for s in subs if not k_adjustable(s)]
        self.k_note.setText("Excel 上でも k（サマリシートの B3〜B5）を書き換えられます" if not big else
                            f"組の数が多すぎて Excel 上で k を変えられない検索元があります（{len(big)} つ。ここで指定した k で出力）")

    def _run(self) -> None:
        if self.result is None:
            self._load()
            if self.result is None:
                return
        res = self.result
        out_dir = Path(self.out_edit.text().strip() or res.gallery_dir)
        unit = "pair" if self.rb_pair.isChecked() else "track"
        try:
            ks = k_values(self.k_spins) if unit == "track" else res.topk_pcts
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        result_path = self.result_edit.text().strip()
        self.settings.update(result_path=result_path, output_dir=self.out_edit.text().strip(), unit=unit)
        if unit == "track":             # 画像ペア単位は k を使わないので、追跡ID単位で指定した k を残す
            self.settings["topk_pcts"] = list(ks)
        save_similarity_score_report_settings(self.settings)

        def work(progress):            # 検索元ごとに別のファイル（類似確率と同じ）
            return unit, write_reports(out_dir, res, unit, ks, result_path, progress)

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
        unit, (outs, skipped) = r
        folder = outs[0][0].parent if outs else ""
        self.status.setText(f"完了: {len(outs)} ファイル（{folder}）" + (f" / 出せなかった検索元 {len(skipped)}" if skipped else ""))
        names = "\n".join(p.name for p, _ in outs)
        skip_text = ("\n\n出せなかった検索元（追跡ID単位なら出せます）:\n" + "\n".join(skipped)) if skipped else ""
        if unit == "pair":
            QMessageBox.information(self, TITLE, f"Excel（画像ペア単位）を検索元ごとに {len(outs)} ファイル出力しました。\n{folder}\n\n{names}"
                                    + skip_text)
            return
        formula = all(info["formula"] for _, info in outs)
        QMessageBox.information(self, TITLE, f"Excel を検索元ごとに {len(outs)} ファイル出力しました。\n{folder}\n\n{names}\n\n"
                                + ("上位k%平均の k（3 つ）は Excel の「サマリ」シートの B3〜B5 で変えられます。" if formula
                                   else "上位k%平均は指定した k で計算した値です（Excel 上で変えられないファイルがあります）。"))

    def _on_failed(self, msg: str) -> None:
        self._finish()
        self.status.setText("失敗しました")
        QMessageBox.critical(self, TITLE, f"エラーが発生しました:\n{msg}")
