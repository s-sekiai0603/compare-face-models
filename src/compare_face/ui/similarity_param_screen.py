"""類似確率パラメータ算出画面（確率パラメータ類推フェーズ）。

同一人物の追跡ID情報から同一人物 / 別人の追跡ID組合せを作って確認し、画像ペアの類似度から Beta 分布のパラメータを推定して
ini に出力する（類似確率レポート出力画面が読む）。処理本体は core/similarity_prob/。"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu, QMessageBox,
    QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core.common.settings import load_similarity_param_settings, save_similarity_param_settings
from ..core.similarity_prob.beta import default_prior
from ..core.similarity_prob.chart import beta_chart
from ..core.similarity_prob.compute import FEATURE_MODEL, LANDMARK_MODEL
from ..core.similarity_prob.pairs import PairItem, required_diff_image_pairs, same_pairs, suggest_diff_pairs
from ..core.similarity_prob.param_run import ParamResult, run_param_calc
from ..core.similarity_prob.spec import TrackIndex, TrackKey, parse_group, parse_groups
from .similarity_common import FigureView, FuncWorker
from .widgets import add_path_row

TITLE = "類似確率パラメータ算出"
STATE_FILE = "similarity_param_state.json"
COLS = ["種別", "追跡ID A", "追跡ID B", "画像ペア数", "備考", "追跡ID A の顔画像", "追跡ID B の顔画像"]
COL_FACE_A, COL_FACE_B = 5, 6
FACE_H = 80     # 一覧に出す採用画像（顔のみ）の高さ(px)
FACE_PER_ROW = 10   # 顔画像を 1 行に並べる最大枚数（超えるとセル内で折り返す）
FACE_GAP = 4


def _logistic_text(p, comparison: dict | None) -> str:
    """ロジスティック回帰の推定結果と、Beta との比較（学習に使った画像ペアでの値。参考）。"""
    lg = p.logistic
    if lg is None:
        return ""
    text = (f"ロジスティック回帰（類似度のみ）: logit P = {lg.w:.4f}·s {lg.b:+.4f}  "
            f"画像ペア 同一 {lg.n_same} / 別人 {lg.n_diff}（学習時の事前確率 {lg.prior_train:.4f}。確率を出すときは事前確率に付け替え）")
    if comparison:
        b, g = comparison["beta"], comparison["logistic"]
        text += (f"\nBeta と比較（学習データ・事前確率は学習時の比。参考値）  対数損失 Beta {b['log_loss']:.4f} / ロジスティック {g['log_loss']:.4f}"
                 f"　Brier Beta {b['brier']:.4f} / ロジスティック {g['brier']:.4f}　AUC Beta {b['auc']:.4f} / ロジスティック {g['auc']:.4f}")
    return text


def _summary_box() -> QPlainTextEdit:
    """件数等の情報を出す、折り返し・スクロールできる読み取り専用のテキストエリア。"""
    box = QPlainTextEdit()
    box.setReadOnly(True)
    box.setLineWrapMode(QPlainTextEdit.WidgetWidth)
    box.setMaximumHeight(70)
    return box


class FaceThumb(QLabel):
    """顔画像 1 枚。クリックで選択（Ctrl で複数）、右クリックのメニューで「採用しない / 採用に戻す」。"""

    def __init__(self, strip: "FaceStrip", i: int, pm: QPixmap, rejected: bool):
        super().__init__()
        self.strip, self.i = strip, i
        if rejected:      # 薄くして赤い × を重ねる
            dim = QPixmap(pm.size())
            dim.fill(Qt.transparent)
            p = QPainter(dim)
            p.setOpacity(0.35)
            p.drawPixmap(0, 0, pm)
            p.setOpacity(1.0)
            p.setPen(QPen(QColor("red"), 3))
            p.drawLine(4, 4, pm.width() - 4, pm.height() - 4)
            p.drawLine(pm.width() - 4, 4, 4, pm.height() - 4)
            p.end()
            pm = dim
        self.setPixmap(pm)
        self.setFixedSize(pm.width() + 6, pm.height() + 6)
        self.setAlignment(Qt.AlignCenter)
        self.set_selected(False)

    def set_selected(self, sel: bool) -> None:
        self.setStyleSheet(f"border: 3px solid {'#1e90ff' if sel else 'transparent'};")

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.LeftButton:
            self.strip.click(self.i, bool(ev.modifiers() & Qt.ControlModifier))
        elif ev.button() == Qt.RightButton:
            self.strip.right_click(self.i, ev.globalPosition().toPoint())


class FaceStrip(QWidget):
    """追跡ID 1 件の顔画像の並び（FACE_PER_ROW 枚ごとに折り返す）。"""

    def __init__(self, screen, entries: list):
        super().__init__()
        self.screen = screen
        self.entries = entries
        self.thumbs: list[FaceThumb] = []
        self.sel: set[int] = set()
        lay = QGridLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(FACE_GAP)
        lay.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        for i, e in enumerate(entries):
            pm = screen._thumb(e)
            if pm.isNull():
                continue
            t = FaceThumb(self, i, pm, e.face_path in screen.rejected)
            self.thumbs.append(t)
            lay.addWidget(t, i // FACE_PER_ROW, i % FACE_PER_ROW)
        if not self.thumbs:
            lay.addWidget(QLabel("（顔画像なし）"), 0, 0)

    def _redraw(self) -> None:
        for t in self.thumbs:
            t.set_selected(t.i in self.sel)

    def clear_selection(self) -> None:
        self.sel.clear()
        self._redraw()

    def click(self, i: int, additive: bool) -> None:
        self.screen._clear_strip_selection(self)
        if additive:
            self.sel ^= {i}
        else:
            self.sel = {i}
        self._redraw()

    def right_click(self, i: int, pos) -> None:
        if i not in self.sel:
            self.click(i, False)
        paths = [self.entries[j].face_path for j in sorted(self.sel)]
        adopted = [p for p in paths if p not in self.screen.rejected]
        rejected = [p for p in paths if p in self.screen.rejected]
        menu = QMenu(self)
        a_rej = menu.addAction(f"採用しない（{len(adopted)} 枚）")
        a_rej.setEnabled(bool(adopted))
        a_back = menu.addAction(f"採用に戻す（{len(rejected)} 枚）")
        a_back.setEnabled(bool(rejected))
        act = menu.exec(pos)
        if act is a_rej:
            self.screen._set_rejected(adopted, True)
        elif act is a_back:
            self.screen._set_rejected(rejected, False)


class PairListDialog(QDialog):
    """組合せ提案の結果一覧と編集（ボタンの処理は SimilarityParamScreen が持つ）。"""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(f"{TITLE} - 組合せ一覧")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
        self.resize(1200, 700)
        lay = QVBoxLayout(self)
        self.summary = _summary_box()
        lay.addWidget(self.summary)
        bar = QHBoxLayout()
        self.btn_more = QPushButton("別人の組合せを追加提案")
        self.btn_add = QPushButton("別人の組合せを手で追加...")
        self.btn_toggle = QPushButton("選択行の同一/別人を切替")
        self.btn_del = QPushButton("選択行を削除")
        for b in (self.btn_more, self.btn_add, self.btn_toggle, self.btn_del):
            bar.addWidget(b)
        bar.addStretch()
        btn_close = QPushButton("閉じる")
        btn_close.clicked.connect(self.close)
        bar.addWidget(btn_close)
        lay.addLayout(bar)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.table, 1)


class SimilarityParamScreen(QWidget):
    back_requested = Signal()

    def __init__(self):
        super().__init__()
        self.settings = load_similarity_param_settings()
        self.worker: FuncWorker | None = None
        self.index: TrackIndex | None = None
        self.items: list[PairItem] = []
        self._seed = 0
        self.rejected: set[Path] = set()     # 不採用にした顔画像（全組合せ共通）
        self._pm_cache: dict = {}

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

        # 組合せの一覧と編集は別ダイアログ（提案後に自動で開く。「組合せ一覧を開く」でも開ける）
        self.dlg = PairListDialog(self)
        self.table = self.dlg.table
        self.btn_more, self.btn_add, self.btn_toggle, self.btn_del = self.dlg.btn_more, self.dlg.btn_add, self.dlg.btn_toggle, self.dlg.btn_del

        bar = QHBoxLayout()
        self.btn_suggest = QPushButton("組合せを提案")
        self.btn_list = QPushButton("組合せ一覧を開く（確認・編集）...")
        bar.addWidget(self.btn_suggest)
        bar.addWidget(self.btn_list)
        self.btn_save_state = QPushButton("状態を保存...")
        self.btn_load_state = QPushButton("状態を読込...")
        bar.addWidget(self.btn_save_state)
        bar.addWidget(self.btn_load_state)
        self.btn_save_state.clicked.connect(self._save_state)
        self.btn_load_state.clicked.connect(self._load_state)
        bar.addStretch()
        root.addLayout(bar)
        self.btn_list.clicked.connect(self._open_list)
        self.btn_suggest.clicked.connect(self._suggest)
        self.btn_more.clicked.connect(self._suggest_more)
        self.btn_add.clicked.connect(self._add_diff)
        self.btn_toggle.clicked.connect(self._toggle)
        self.btn_del.clicked.connect(self._delete)

        self.summary = _summary_box()
        root.addWidget(self.summary)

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
        for b in (self.btn_suggest, self.btn_more, self.btn_add, self.btn_toggle, self.btn_del, self.btn_calc, self.btn_back,
                  self.btn_save_state, self.btn_load_state):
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
            self.index.rejected = self.rejected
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
            self._open_list()

        self._run(work, done)

    def _fit_columns(self) -> None:
        """備考列までは内容の幅、A・B の顔画像の列は残りの幅を 2 等分。"""
        t = self.table
        for c in range(COL_FACE_A):
            t.resizeColumnToContents(c)
        rest = t.viewport().width() - sum(t.columnWidth(c) for c in range(COL_FACE_A))
        w = max(rest // 2, 200)
        t.setColumnWidth(COL_FACE_A, w)
        t.setColumnWidth(COL_FACE_B, w)

    # ---- 状態の保存・読込（組合せ・不採用の顔画像・入力内容） ----
    def _rel(self, p: Path) -> str:
        root = Path(self.gallery_edit.text().strip())
        try:
            return p.relative_to(root).as_posix()
        except ValueError:
            return str(p)

    def _save_state(self) -> None:
        if not self.items and not self.rejected:
            QMessageBox.information(self, TITLE, "保存する組合せ・不採用の顔画像がありません。")
            return
        gdir = self.gallery_edit.text().strip()
        start = str(Path(gdir) / STATE_FILE) if gdir and Path(gdir).is_dir() else STATE_FILE
        path, _ = QFileDialog.getSaveFileName(self, "状態を保存", start, "JSON (*.json)")
        if not path:
            return
        data = {
            "version": 1,
            "gallery_dir": gdir,
            "groups_text": self.groups_edit.toPlainText(),
            "auto_prior": self.cb_auto.isChecked(),
            "prior": self.spin.value(),
            "seed": self._seed,
            "items": [{"a": i.a.text(), "b": i.b.text(), "same": i.same, "user_added": i.user_added} for i in self.items],
            "rejected_faces": sorted(self._rel(p) for p in self.rejected),
        }
        try:
            Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError as e:
            QMessageBox.critical(self, TITLE, f"保存できませんでした:\n{e}")
            return
        self.status.setText(f"状態を保存しました: {path}")

    def _load_state(self) -> None:
        gdir = self.gallery_edit.text().strip()
        path, _ = QFileDialog.getOpenFileName(self, "状態を読込", gdir if gdir and Path(gdir).is_dir() else "", "JSON (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            gallery = str(data["gallery_dir"])
            if not Path(gallery).is_dir():
                raise ValueError(f"保存時の比較対象フォルダが見つかりません: {gallery}")
            parsed = []
            for d in data["items"]:
                a, = parse_group(d["a"])
                b, = parse_group(d["b"])
                parsed.append((a, b, bool(d["same"]), bool(d.get("user_added", False))))
            rel = [str(x) for x in data.get("rejected_faces", [])]
        except (OSError, ValueError, KeyError, TypeError) as e:
            QMessageBox.warning(self, TITLE, f"状態ファイルを読み込めません:\n{e}")
            return
        self.gallery_edit.setText(gallery)      # 索引を作り直す（textChanged で破棄）
        self.groups_edit.setPlainText(str(data.get("groups_text", "")))
        self.cb_auto.setChecked(bool(data.get("auto_prior", True)))
        self.spin.setValue(min(max(float(data.get("prior", 0.5)), 0.0001), 0.9999))
        self._seed = int(data.get("seed", 0))
        root = Path(gallery)

        def work(progress):
            idx = self._ensure_index(progress)
            items = [PairItem(idx.canonical(a) or a, idx.canonical(b) or b, same, 0, ua) for a, b, same, ua in parsed]
            return items, {Path(x) if Path(x).is_absolute() else root / x for x in rel}

        def done(r):
            self.items, rej = r
            self.rejected.clear()
            self.rejected.update(rej)
            for it in self.items:
                it.n_images = len(self.index.entries_of(it.a)) * len(self.index.entries_of(it.b))
            self._refresh(f"状態を読み込みました（不採用の顔画像 {len(self.rejected)} 枚）: {path}")
            self._open_list()

        self._run(work, done)

    def _open_list(self) -> None:
        self.dlg.showMaximized()
        QTimer.singleShot(0, self._fit_columns)      # 最大化後の幅で列幅を決める
        self.dlg.raise_()
        self.dlg.activateWindow()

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
            idx.rejected = self.rejected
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

    def _thumb(self, e) -> QPixmap:
        pm = self._pm_cache.get(e.face_path)
        if pm is None:
            src = QPixmap(str(e.face_path)) if e.face_path else QPixmap()
            pm = src if src.isNull() else src.scaledToHeight(FACE_H, Qt.SmoothTransformation)
            self._pm_cache[e.face_path] = pm
        return pm

    def _face_strip(self, key: TrackKey) -> QWidget:
        """追跡ID 1 件の採用条件を満たす顔画像を並べたウィジェット。不採用の画像は薄く表示する。"""
        entries = self.index.candidates_of(key) if self.index is not None else []
        return FaceStrip(self, [e for e in entries if e.face_path])

    def _clear_strip_selection(self, keep: "FaceStrip") -> None:
        for r in range(self.table.rowCount()):
            for c in (COL_FACE_A, COL_FACE_B):
                w = self.table.cellWidget(r, c)
                if isinstance(w, FaceStrip) and w is not keep:
                    w.clear_selection()

    def _set_rejected(self, paths: list, reject: bool) -> None:
        """顔画像を不採用にする / 採用に戻す。同じ顔画像を使う全組合せに反映する。"""
        if reject:
            self.rejected.update(paths)
        else:
            self.rejected.difference_update(paths)
        if self.index is not None:
            for it in self.items:
                it.n_images = len(self.index.entries_of(it.a)) * len(self.index.entries_of(it.b))
        self._refresh(f"顔画像 {len(paths)} 枚を{'不採用' if reject else '採用'}にしました（不採用の顔画像 合計 {len(self.rejected)} 枚）",
                      select=self.table.currentRow())

    def _refresh(self, note: str = "", select: int = -1) -> None:
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(self.items):
            vals = ["同一" if it.same else "別人", it.a.label(), it.b.label(), str(it.n_images), "手動変更・追加" if it.user_added else ""]
            for c, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                if it.same:
                    cell.setForeground(Qt.red)
                self.table.setItem(r, c, cell)
            self.table.setCellWidget(r, COL_FACE_A, self._face_strip(it.a))
            self.table.setCellWidget(r, COL_FACE_B, self._face_strip(it.b))
            self.table.setRowHeight(r, max(self.table.cellWidget(r, COL_FACE_A).sizeHint().height(),
                                           self.table.cellWidget(r, COL_FACE_B).sizeHint().height(), 30) + 8)
        self._fit_columns()
        ns = sum(1 for i in self.items if i.same)
        ps = sum(i.n_images for i in self.items if i.same)
        pd_ = sum(i.n_images for i in self.items if not i.same)
        text = (f"同一 {ns} 組合せ（画像ペア {ps}）/ 別人 {len(self.items) - ns} 組合せ（画像ペア {pd_}）"
                f"/ 別人の画像ペア数の目標 {required_diff_image_pairs(ps)}" + (f"　{note}" if note else ""))
        self.summary.setPlainText(text)
        self.dlg.summary.setPlainText(text)
        self._update_prior()
        if select >= 0:
            self.table.selectRow(select)

    def _update_prior(self) -> None:
        auto = self.cb_auto.isChecked()
        self.spin.setEnabled(not auto)
        if auto:
            ns = sum(1 for i in self.items if i.same)
            self.spin.setValue(min(max(default_prior(ns, len(self.items) - ns), 0.0001), 0.9999))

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
            return run_param_calc(d, items, groups, prior, progress, index=self._ensure_index(progress))

        self._run(work, self._on_done)

    def _on_done(self, r: ParamResult) -> None:
        p = r.params
        self.status.setText(f"完了: {r.ini_path}")
        self.result_label.setText(
            f"同一人物: Beta(α={p.same.alpha:.4f}, β={p.same.beta:.4f})  類似度 平均 {p.same.mean:.4f} / 標準偏差 {p.same.std:.4f} / 画像ペア {p.same.n} 件（{r.n_same_pairs} 組合せ）\n"
            f"別人: Beta(α={p.diff.alpha:.4f}, β={p.diff.beta:.4f})  類似度 平均 {p.diff.mean:.4f} / 標準偏差 {p.diff.std:.4f} / 画像ペア {p.diff.n} 件（{r.n_diff_pairs} 組合せ）\n"
            f"{_logistic_text(p, r.comparison)}\n"
            f"事前確率 {p.prior:.4f}　出力: {r.ini_path}")
        self.figure.set_figure(beta_chart(p.same, p.diff, r.sims_same, r.sims_diff, p.prior, p.logistic))
        QMessageBox.information(self, TITLE, f"パラメータを算出し ini に出力しました。\n{r.ini_path}")
