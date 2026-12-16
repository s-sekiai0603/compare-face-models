"""類似スコア算出画面。

検索元（追跡ID または顔画像）と比較対象フォルダの各追跡IDの類似スコア（最大値・平均値・中央値・上位k%平均・代表ベクトル。比べるために最大値も）を
顔の高さ 40px 以上（類似確率と同じ）の画像で出し、分布図と同一人物の順位を画面で確かめて算出結果ファイルに保存する。
プレビューは「単位」で追跡ID単位（組をまとめたスコア）と画像ペア単位（画像ペア 1 組ずつの類似度）を切り替える
（類似スコアレポート出力画面が読む）。処理本体は core/similarity_score/。"""
from __future__ import annotations

import math
import re
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QFrame, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QRadioButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from ..core.common.settings import load_similarity_score_calc_settings, save_similarity_score_calc_settings
from ..core.similarity_prob.compute import FEATURE_MODEL, LANDMARK_MODEL
from ..core.report.gallery import EXCLUDED_DIR_NAMES, QUERY_SETS_DIR_NAME
from ..core.similarity_prob.spec import TrackKey, parse_group
from ..core.similarity_score.calc import ADOPT_TEXT, DEFAULT_MIN_ASPECT, check_min_aspect, run_score_calc
from ..core.similarity_score.chart import pair_preview_figure, pair_same_rows, preview_figure, same_rank_rows
from ..core.similarity_score.person_book import PERSON_BOOK_NAME, Person, PersonTrack, person_book_path, read_person_book
from ..core.similarity_score.result import ScoreResult
from ..core.similarity_score.scores import CHART_METHODS, DEFAULT_TOPK_PCTS, METHODS, THRESHOLDS, check_topk_pcts, method_label
from .similarity_common import FigureView, FuncWorker
from .widgets import add_path_row, fixed_label

TITLE = "類似スコア算出"
PERSONS = "ABCDE"                       # 同一人物の追跡ID情報の欄（人物A〜E）


def _natural(s: str):
    return [(0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in re.split(r"(\d+)", s) if p]


def key_text(k: TrackKey) -> str:
    """追跡IDの書き方（動画ファイル名は拡張子なし）: Cam4|20260311114210|79"""
    return k.text(ext="")


def camera_dirs(root: Path) -> dict[str, list[Path]]:
    """比較対象フォルダの中の Cam で始まるフォルダ（カメラ名 → フォルダ）。カメラ名 > 動画 > 追跡ID の作りで、
    比較対象フォルダの直下か、その 1 つ下（抽出の日時フォルダの下）にあるもの。"""
    out: dict[str, list[Path]] = {}
    if not root.is_dir():
        return out
    top = _dirs(root)
    # 1 つ下を探すのは日時フォルダだけ（カメラのフォルダの中の「Cam…」で始まる動画、検索元セット、隠しフォルダはカメラにしない）
    runs = [x for x in top if not x.name.lower().startswith("cam") and x.name != QUERY_SETS_DIR_NAME and not x.name.startswith(".")]
    for c in top + [c for d in runs for c in _dirs(d)]:
        if c.name.lower().startswith("cam"):
            out.setdefault(c.name, []).append(c)
    return dict(sorted(out.items(), key=lambda kv: _natural(kv[0])))


def _dirs(d: Path) -> list[Path]:
    try:
        return [c for c in d.iterdir() if c.is_dir()]
    except OSError:
        return []


def sub_dirs(parents: list[Path]) -> dict[str, list[Path]]:
    """フォルダたちの下のフォルダ（名前 → フォルダ。old フォルダは除く）。"""
    out: dict[str, list[Path]] = {}
    for d in parents:
        try:
            for c in d.iterdir():
                if c.is_dir() and c.name.lower() not in EXCLUDED_DIR_NAMES:
                    out.setdefault(c.name, []).append(c)
        except OSError:
            continue
    return dict(sorted(out.items(), key=lambda kv: _natural(kv[0])))


def make_k_spins(row: QHBoxLayout, values) -> list[QDoubleSpinBox]:
    """上位k%平均の k を 3 つ入れる欄（類似スコア算出・類似スコアレポート出力の画面で共用）。values が 3 つの数でなければ既定値。"""
    try:
        ks = check_topk_pcts(values)
    except (TypeError, ValueError):
        ks = DEFAULT_TOPK_PCTS
    row.addWidget(QLabel("上位k%平均の k"))
    spins = []
    for i, k in enumerate(ks):
        sp = QDoubleSpinBox()
        sp.setRange(0.1, 100.0)
        sp.setDecimals(1)
        sp.setSuffix(" %")
        sp.setValue(float(k))
        sp.setToolTip(f"k{i + 1}（3 つとも違う値にする）")
        row.addWidget(sp)
        spins.append(sp)
    return spins


def k_values(spins: list[QDoubleSpinBox]) -> tuple[float, ...]:
    """3 つの k（重複・範囲外は ValueError）。"""
    return check_topk_pcts([sp.value() for sp in spins])


class SimilarityScoreCalcScreen(QWidget):
    back_requested = Signal()

    def __init__(self):
        super().__init__()
        self.settings = load_similarity_score_calc_settings()
        self.worker: FuncWorker | None = None
        self.result: ScoreResult | None = None

        # 画面の高さが足りないとき（検索元の一覧を 10 行にしたので 1080px の画面に収まらない）は縦にスクロールする
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        root = QVBoxLayout(content)
        title = QLabel(TITLE + "（最大値・平均値・中央値・上位k%平均・代表ベクトル）")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        root.addWidget(title)
        note = QLabel(f"特徴量: {FEATURE_MODEL} / ランドマーク: {LANDMARK_MODEL}\n顔の採用基準: {ADOPT_TEXT}")
        note.setWordWrap(True)
        root.addWidget(note)

        self.gallery_edit = QLineEdit(self.settings["gallery_dir"])
        add_path_row(root, "比較対象フォルダ", self.gallery_edit, self._pick_gallery)
        self.gallery_edit.editingFinished.connect(self._on_gallery_changed)
        self.book: dict[int, Person] = {}                  # 検証用人物の一覧（人物No → 人物）
        self.track_info: dict[TrackKey, PersonTrack] = {}  # 追跡ID → 時間・向き（検索元の一覧に添える）

        gbox = QGroupBox("同一人物の追跡ID情報（人物A〜E。1 欄 = 1 人。書式: (カメラID)|(動画ファイル（拡張子なし）)|(追跡ID)&…）")
        gl = QVBoxLayout(gbox)
        irow = QHBoxLayout()
        irow.addWidget(QLabel("入れ方"))
        self.rb_pick = QRadioButton("選択する（比較対象フォルダのカメラ → 動画 → 追跡ID から選んで人物に追加）")
        self.rb_text = QRadioButton("テキスト")
        self.input_group = QButtonGroup(self)
        for rb in (self.rb_pick, self.rb_text):
            self.input_group.addButton(rb)
            irow.addWidget(rb)
        irow.addStretch()
        gl.addLayout(irow)
        self.pick_box = QWidget()
        pl = QHBoxLayout(self.pick_box)
        pl.setContentsMargins(0, 0, 0, 0)
        self.cam_combo, self.video_combo, self.tid_combo, self.person_combo = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        for label, cb, stretch in (("カメラ", self.cam_combo, 1), ("動画", self.video_combo, 2), ("追跡ID", self.tid_combo, 1),
                                   ("追加先", self.person_combo, 1)):
            pl.addWidget(QLabel(label))
            pl.addWidget(cb, stretch)
        for name in PERSONS:
            self.person_combo.addItem(f"人物{name}")
        btn_add = QPushButton("追加")
        btn_add.clicked.connect(self._add_picked)
        pl.addWidget(btn_add)
        btn_reload = QPushButton("フォルダを読み直す")
        btn_reload.clicked.connect(self._load_cameras)
        pl.addWidget(btn_reload)
        gl.addWidget(self.pick_box)
        self.cam_combo.currentIndexChanged.connect(self._load_videos)
        self.video_combo.currentIndexChanged.connect(self._load_tids)
        saved = [str(x) for x in (self.settings.get("persons") or [])][:len(PERSONS)]
        self._migrate_note = ""
        if not any(x.strip() for x in saved) and self.settings.get("groups_text"):     # 以前の設定（1 行 1 名）
            lines = [ln for ln in str(self.settings["groups_text"]).splitlines() if ln.strip()]
            saved = lines[:len(PERSONS)]
            if len(lines) > len(PERSONS):
                self._migrate_note = (f"以前の設定の同一人物の追跡ID情報のうち {len(PERSONS) + 1} 行目以降（{len(lines) - len(PERSONS)} 人）は"
                                      "人物A〜E に入りきらないので入れていません: " + " / ".join(lines[len(PERSONS):]))
        saved += [""] * (len(PERSONS) - len(saved))
        self.person_edits: list[QLineEdit] = []
        self.person_no_combos: list[QComboBox] = []       # 人物No（検証用人物の一覧の人。選ぶとその欄に追跡IDを入れる）
        for i, (name, text) in enumerate(zip(PERSONS, saved)):
            row = QHBoxLayout()
            row.addWidget(fixed_label(f"人物{name}"))
            cb = QComboBox()
            cb.setMinimumWidth(210)
            cb.setToolTip(f"比較対象フォルダの「{PERSON_BOOK_NAME}」の人物No。選ぶと、その人の追跡IDをこの欄に入れ（上書き）、検索元にチェックする")
            cb.activated.connect(lambda idx, i=i: self._apply_person_no(i, idx))
            row.addWidget(cb)
            e = QLineEdit(self._no_ext(text))
            e.setPlaceholderText("例: Cam4|20260311114210|79&Cam3|20260311120205|29")
            e.textChanged.connect(lambda _=None, i=i: self._on_person_text(i))
            row.addWidget(e, 1)
            b = QPushButton("クリア")
            b.clicked.connect(lambda _=False, e=e: e.clear())
            row.addWidget(b)
            gl.addLayout(row)
            self.person_edits.append(e)
            self.person_no_combos.append(cb)
        self.person_no_note = QLabel("")
        self.person_no_note.setWordWrap(True)
        gl.addWidget(self.person_no_note)
        root.addWidget(gbox)
        (self.rb_text if self.settings.get("group_input") == "text" else self.rb_pick).setChecked(True)
        self.rb_pick.toggled.connect(lambda on: self.pick_box.setVisible(on))
        self.pick_box.setVisible(self.rb_pick.isChecked())
        self._load_cameras()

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
        sl.addWidget(QLabel("検索元の追跡ID（上の人物A〜E の追跡ID。チェックした追跡IDを 1 つずつ検索元にする = 類似確率と同じ。"
                            "レポートは検索元ごとに別のファイル。同じ人物の追跡IDが同一人物（赤）になる）"))
        self.track_list = QListWidget()
        rowh = max(self.track_list.fontMetrics().height() + 6, 20)      # チェックボックス付きの 1 行の高さ
        self.track_list.setFixedHeight(rowh * 10 + 2 * self.track_list.frameWidth() + 4)    # 10 行見える高さ
        sl.addWidget(self.track_list)
        brow = QHBoxLayout()
        for text, on in (("人物A〜E の追跡IDをすべて検索元にする", True), ("すべて外す", False)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, on=on: self._check_all(on))
            brow.addWidget(b)
        brow.addStretch()
        sl.addLayout(brow)
        checked = list(self.settings.get("source_tracks") or [])
        if not checked and self.settings.get("source_track"):      # 以前の設定（検索元 1 つ）
            checked = [self.settings["source_track"]]
        # チェックした追跡IDは一覧とは別に持つ（入力途中で書式が崩れた行の追跡IDが一覧から一時的に消えても、チェックを失わない）
        self._checked_keys: set = set()
        for t in checked:
            try:
                self._checked_keys.update(parse_group(t))
            except ValueError:
                continue
        self.track_list.itemChanged.connect(self._on_item_changed)
        self._load_book()
        for e in self.person_edits:
            e.textChanged.connect(self._refresh_tracks)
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
        self.k_spins = make_k_spins(prow, self.settings["topk_pcts"])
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
        prow.addWidget(QLabel(f"顔の高さ: {' / '.join(f'{t:g}' for t in THRESHOLDS)}px 以上の画像（検索元・同一人物・他人のすべてに当てる。類似確率と同じ）"))
        prow.addStretch()
        root.addLayout(prow)
        self.dump_check = QCheckBox("検索元・検索対象顔画像出力（特徴量抽出に使った検索元・検索対象の顔画像を debug\\debug_pic\\(タイムスタンプ)\\(カメラID)_(映像ファイル)_(追跡ID) に出す）")
        self.dump_check.setChecked(bool(self.settings.get("dump_faces")))
        root.addWidget(self.dump_check)

        # 顔の縦横比率（顔枠の横÷縦）: チェックを入れると下限を入れられる（既定は使わない・下限 0.48）
        arow = QHBoxLayout()
        self.aspect_check = QCheckBox("顔の縦横比率（顔枠の横÷縦）")
        self.aspect_check.setChecked(bool(self.settings.get("min_aspect_on")))
        self.aspect_edit = QLineEdit(self._aspect_text(self.settings.get("min_aspect")))
        self.aspect_edit.setFixedWidth(70)
        self.aspect_edit.setToolTip("顔検出の顔枠の 幅(px) ÷ 高さ(px) がこの値未満の顔画像を、検索元・同一人物・他人のすべてで使わない")
        self.aspect_edit.setEnabled(self.aspect_check.isChecked())
        self.aspect_check.toggled.connect(self.aspect_edit.setEnabled)
        arow.addWidget(self.aspect_check)
        arow.addWidget(self.aspect_edit)
        arow.addWidget(QLabel("未満の顔画像を使わない（検索元・同一人物・他人のすべてに当てる）"))
        arow.addStretch()
        root.addLayout(arow)

        self.mask_check = QCheckBox("マスク着用の横顔画像を不採用（両目のランドマークが両方は検出されていない かつ マスク着用の顔画像を使わない）")
        self.mask_check.setChecked(bool(self.settings.get("exclude_masked_profile")))
        self.mask_check.setToolTip("オン: 両目のランドマークが両方とも / 片方検出されていない画像のうち、models\\det_mask\\det_mask.pt の判定で"
                                   "マスクを着用している画像を、検索元・同一人物・他人のすべてで算出対象外にする")
        root.addWidget(self.mask_check)

        # 検索先: チェックを入れると Excel（検証用人物の一覧）の人物の追跡IDだけ（既定は比較対象フォルダの全追跡ID）
        trow = QHBoxLayout()
        self.book_check = QCheckBox(f"Excel を対象にする（検索先を「{PERSON_BOOK_NAME}」の人物の追跡IDだけにする）")
        self.book_check.setChecked(bool(self.settings.get("target_book_on")))
        self.book_check.setToolTip("オン: 比較対象フォルダの検証用人物の一覧に載っている追跡ID（と人物A〜E・同一人物に入れた追跡ID）だけを検索先にする。\n"
                                   "オフ: 比較対象フォルダの全追跡IDを検索先にする。\n"
                                   "どちらでも追跡IDごとのスコアは同じ。他人と比べて出す値（順位・他人の最高との差・カメラごとの件数や平均）と"
                                   "総追跡ID数が変わる")
        trow.addWidget(self.book_check)
        trow.addWidget(QLabel("オフ = 比較対象フォルダの全追跡ID"))
        trow.addStretch()
        root.addLayout(trow)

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
            self.method_combo.addItem(method_label(m, [sp.value() for sp in self.k_spins]), m)
        crow.addSpacing(16)
        crow.addWidget(QLabel("単位"))
        self.rb_unit_track = QRadioButton("追跡ID")
        self.rb_unit_pair = QRadioButton("画像ペア")
        self.unit_group = QButtonGroup(self)
        for rb in (self.rb_unit_track, self.rb_unit_pair):
            self.unit_group.addButton(rb)
            crow.addWidget(rb)
        self.rb_unit_track.setChecked(True)
        self.rb_unit_track.setToolTip("検索元 × 検索先の追跡IDごとに、画像ペアの類似度を 1 つのスコアにまとめる（方法を選ぶ）")
        self.rb_unit_pair.setToolTip("検索元の画像 1 枚 × 検索先の画像 1 枚の組を 1 点ずつ（まとめない）。順位は他人の画像ペアの中で何位か")
        self.rb_unit_track.toggled.connect(self._show)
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
            self._on_gallery_changed()

    def _pick_image(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "検索元の顔画像を選択", self.image_edit.text() or self.gallery_edit.text(),
                                           "顔画像 (*_face.jpg)")
        if f:
            self.image_edit.setText(f)

    @staticmethod
    def _aspect_text(value) -> str:
        """設定の縦横比率の下限を欄の文字に（読めない値なら既定の 0.48）。"""
        try:
            v = check_min_aspect(value)
        except ValueError:
            v = None
        return f"{v if v is not None else DEFAULT_MIN_ASPECT:g}"

    def _update_enabled(self) -> None:
        t = self.rb_track.isChecked()
        self.track_list.setEnabled(t)
        self.image_edit.setEnabled(not t)
        self.same_edit.setEnabled(not t)

    # ---- 検索元の追跡ID（人物A〜E の追跡IDをチェックで選ぶ） ----
    def _track_items(self) -> list[tuple[str, TrackKey]]:
        """人物A〜E に書いた追跡ID [(人物の名前, 追跡ID)]（書いた順。重複なし）。書式の誤りのある欄は飛ばす。"""
        out: dict[TrackKey, str] = {}
        for name, e in zip(PERSONS, self.person_edits):
            try:
                for k in parse_group(e.text()):
                    out.setdefault(k, name)
            except ValueError:
                continue
        return [(name, k) for k, name in out.items()]

    def _checked_texts(self) -> list[str]:
        return [self.track_list.item(i).data(Qt.UserRole) for i in range(self.track_list.count())
                if self.track_list.item(i).checkState() == Qt.Checked]

    @staticmethod
    def _no_ext(text: str) -> str:
        """書いてある追跡IDを拡張子なしの書き方にする（書式の誤りがあればそのまま）。"""
        try:
            return "&".join(key_text(k) for k in parse_group(text)) if text.strip() else ""
        except ValueError:
            return text

    def _person_groups(self) -> list[list[TrackKey]]:
        """人物A〜E の同一人物の追跡ID情報（空の欄は飛ばす）。書式の誤り・同じ追跡IDを 2 人に入れたら ValueError。"""
        groups, owner = [], {}
        for name, e in zip(PERSONS, self.person_edits):
            if not e.text().strip():
                continue
            try:
                g = parse_group(e.text())
            except ValueError as err:
                raise ValueError(f"人物{name}: {err}") from err
            for k in g:
                if k in owner and owner[k] != name:
                    raise ValueError(f"{key_text(k)} が人物{owner[k]}と人物{name}の両方に入っています（1 つの追跡IDは 1 人だけ）")
                owner[k] = name
            groups.append(g)
        return groups

    # ---- 人物No（比較対象フォルダの検証用人物の一覧） ----
    def _on_gallery_changed(self) -> None:
        """比較対象フォルダを変えたら、選ぶ一覧（カメラ → 動画 → 追跡ID）と人物No を作り直す。"""
        self._load_cameras()
        self._load_book()

    def _load_book(self) -> None:
        """比較対象フォルダの検証用人物の一覧を読み、人物A〜E の人物No の選択肢にする（前に選んだ人物No は、欄の中身が同じなら戻す）。"""
        d = self.gallery_edit.text().strip()
        self.book, self.track_info = {}, {}
        path = person_book_path(d) if d else None
        note = ""
        if path is not None and path.is_file():
            try:
                self.book = read_person_book(path)
            except ValueError as e:
                note = str(e)
        self.track_info = {t.key: t for person in self.book.values() for t in person.tracks}
        saved = list(self.settings.get("person_nos") or [])
        for i, cb in enumerate(self.person_no_combos):
            cb.blockSignals(True)
            cb.clear()
            if self.book:
                cb.addItem("人物No（選ばない）", None)
                for no, person in self.book.items():
                    cb.addItem(person.label(), no)
                no = saved[i] if i < len(saved) else None
                if no in self.book and self.person_edits[i].text() == self._person_text(no):
                    cb.setCurrentIndex(cb.findData(no))
            else:
                cb.addItem("人物No（一覧なし）", None)
                cb.setToolTip(f"比較対象フォルダに「{PERSON_BOOK_NAME}」が無いので選べない")
            cb.setEnabled(bool(self.book))
            cb.blockSignals(False)
        self.person_no_note.setText("　".join(x for x in (note, self._migrate_note) if x))
        self._refresh_tracks()

    def _person_text(self, no: int) -> str:
        """人物No の人の追跡ID（欄に入れる書き方）。"""
        return "&".join(key_text(t.key) for t in self.book[no].tracks)

    def _on_person_text(self, i: int) -> None:
        """欄を手で書き換えた・クリアしたら、その欄の人物No は「選ばない」に戻す（中身と人物No を食い違わせない）。"""
        cb = self.person_no_combos[i]
        no = cb.currentData()
        if no is not None and (no not in self.book or self.person_edits[i].text() != self._person_text(no)):
            cb.blockSignals(True)
            cb.setCurrentIndex(0)
            cb.blockSignals(False)

    def _apply_person_no(self, i: int, index: int) -> None:
        """人物 i（A〜E）の欄に、選んだ人物No の人の追跡IDを入れ（上書き）、その追跡IDを検索元にチェックする（ほかのチェックはそのまま）。"""
        cb = self.person_no_combos[i]
        no = cb.itemData(index)
        if no is None:
            return
        other = [PERSONS[j] for j, c in enumerate(self.person_no_combos) if j != i and c.currentData() == no]
        if other:
            QMessageBox.warning(self, TITLE, f"№{no} はもう人物{other[0]}で選んでいます（1 人は 1 つの欄だけ）。")
            cb.blockSignals(True)
            cb.setCurrentIndex(0)
            cb.blockSignals(False)
            return
        person = self.book[no]
        self.person_edits[i].setText(self._person_text(no))
        cb.blockSignals(True)
        cb.setCurrentIndex(index)               # 上の setText で「選ばない」に戻らないように選び直す
        cb.blockSignals(False)
        self._checked_keys |= {t.key for t in person.tracks}
        self._refresh_tracks()
        self.rb_track.setChecked(True)
        note = f"人物{PERSONS[i]} に {person.label()} を入れ、検索元にチェックしました。"
        if person.skipped:
            note += "追跡IDの無い行（使わない）: " + "、".join(person.skipped)
        mine = {t.key for t in person.tracks}
        clash = []                               # ほかの人物の欄にも入っている追跡ID（一覧は重複を消すので欄を直接見る）
        for j, (name, e) in enumerate(zip(PERSONS, self.person_edits)):
            if j == i or not e.text().strip():
                continue
            try:
                clash += [f"人物{name}: {key_text(k)}" for k in parse_group(e.text()) if k in mine]
            except ValueError:
                continue
        if clash:
            note += "　※ほかの人物の欄にも入っている追跡IDがあります（算出前に直してください）: " + "、".join(clash)
        self.person_no_note.setText(note)

    # ---- 選択する（比較対象フォルダのカメラ → 動画 → 追跡ID） ----
    def _load_cameras(self) -> None:
        d = self.gallery_edit.text().strip()
        self.cams = camera_dirs(Path(d)) if d else {}
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        self.cam_combo.addItems(list(self.cams))
        self.cam_combo.blockSignals(False)
        self._load_videos()

    def _load_videos(self) -> None:
        self.videos = sub_dirs(self.cams.get(self.cam_combo.currentText(), []))
        self.video_combo.blockSignals(True)
        self.video_combo.clear()
        self.video_combo.addItems(list(self.videos))
        self.video_combo.blockSignals(False)
        self._load_tids()

    def _load_tids(self) -> None:
        self.tid_combo.clear()
        self.tid_combo.addItems(list(sub_dirs(self.videos.get(self.video_combo.currentText(), []))))

    def _add_picked(self) -> None:
        """選んだ追跡IDを、追加先の人物の欄の最後に足す（ほかの人物に入っていれば足さない）。"""
        cam, video, tid = self.cam_combo.currentText(), self.video_combo.currentText(), self.tid_combo.currentText()
        if not (cam and video and tid):
            QMessageBox.warning(self, TITLE, "カメラ・動画・追跡IDを選んでください（比較対象フォルダのカメラ > 動画 > 追跡ID のフォルダ）。")
            return
        k = TrackKey(cam, video, tid)
        for name, e in zip(PERSONS, self.person_edits):
            try:
                there = bool(e.text().strip()) and k in parse_group(e.text())
            except ValueError:
                there = False
            if there:
                QMessageBox.information(self, TITLE, f"{key_text(k)} はもう人物{name}に入っています。")
                return
        e = self.person_edits[self.person_combo.currentIndex()]
        e.setText((e.text().strip() + "&" if e.text().strip() else "") + key_text(k))

    def _refresh_tracks(self) -> None:
        """同一人物の追跡ID情報から一覧を作り直す。チェックは _checked_keys から戻す（作り直しではチェックを変えない）。"""
        self.track_list.blockSignals(True)
        try:
            self.track_list.clear()
            for name, k in self._track_items():
                info = self.track_info.get(k)            # 検証用人物の一覧にある追跡IDなら時間・向きを添える（画面だけ）
                extra = "・".join(x for x in (info.time, info.direction) if x) if info else ""
                it = QListWidgetItem(f"人物{name}: {key_text(k)}" + (f"（{extra}）" if extra else ""))
                it.setData(Qt.UserRole, key_text(k))
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if k in self._checked_keys else Qt.Unchecked)
                self.track_list.addItem(it)
        finally:
            self.track_list.blockSignals(False)

    def _on_item_changed(self, it: QListWidgetItem) -> None:
        """チェックを付けた・外したときだけ、チェックした追跡IDを更新する。"""
        key = parse_group(it.data(Qt.UserRole))[0]
        if it.checkState() == Qt.Checked:
            self._checked_keys.add(key)
        else:
            self._checked_keys.discard(key)

    def _check_all(self, on: bool) -> None:
        for i in range(self.track_list.count()):
            self.track_list.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)

    # ---- 算出 ----
    def _calc(self) -> None:
        d = self.gallery_edit.text().strip()
        if not d or not Path(d).is_dir():
            QMessageBox.warning(self, TITLE, "比較対象フォルダを指定してください。")
            return
        image_mode = self.rb_image.isChecked()
        try:
            groups = self._person_groups()
            if image_mode:
                if not Path(self.image_edit.text()).is_file():
                    raise ValueError("検索元の顔画像が見つかりません")
                src = Path(self.image_edit.text())
                same = parse_group(self.same_edit.text()) if self.same_edit.text().strip() else []
            else:
                src, same = [parse_group(t)[0] for t in self._checked_texts()], []
                if not src:
                    raise ValueError("検索元の追跡IDを 1 つ以上チェックしてください（一覧は人物A〜E に入れた追跡ID）")
            ks = k_values(self.k_spins)
            aspect_on = self.aspect_check.isChecked()
            min_aspect = check_min_aspect(self.aspect_edit.text()) if aspect_on else None
            if aspect_on and min_aspect is None:
                raise ValueError(f"顔の縦横比率の下限を入れてください（例: {DEFAULT_MIN_ASPECT:g}）")
            book_on = self.book_check.isChecked()
            target_book = person_book_path(d) if book_on else None
            if target_book is not None and not target_book.is_file():
                raise ValueError(f"比較対象フォルダに「{PERSON_BOOK_NAME}」がありません（Excel を対象にするときに使う）。\n{target_book}")
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        merge_sec = self.merge_spin.value()
        self.settings.update(gallery_dir=d, persons=[e.text() for e in self.person_edits], groups_text="", source_track="",
                             person_nos=[cb.currentData() for cb in self.person_no_combos],
                             group_input="text" if self.rb_text.isChecked() else "select", source_mode="image" if image_mode else "track",
                             source_tracks=self._checked_texts(), source_image=self.image_edit.text(), same_line=self.same_edit.text(),
                             topk_pcts=list(ks), merge_sec=merge_sec, min_aspect_on=aspect_on, target_book_on=book_on,
                             dump_faces=self.dump_check.isChecked(), exclude_masked_profile=self.mask_check.isChecked())
        if min_aspect is not None:
            self.settings["min_aspect"] = min_aspect
        save_similarity_score_calc_settings(self.settings)
        dump = self.dump_check.isChecked()
        mask_off = self.mask_check.isChecked()

        def work(progress):
            return run_score_calc(d, src, groups, same, False, ks, merge_sec, progress, min_aspect=min_aspect, target_book=target_book,
                              dump_faces=dump, exclude_masked_profile=mask_off)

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
        for cb in (self.src_combo, self.th_combo, self.method_combo):
            cb.blockSignals(True)
        for cb in (self.src_combo, self.th_combo):
            cb.clear()
        for s in res.sources:
            self.src_combo.addItem(s.label)
        for th in res.thresholds:
            self.th_combo.addItem(f"{res.th_text(th)}（総追跡ID数 {res.counts.get(f'{th:g}', {}).get('tracks', 0):,}）")
        idx40 = next((i for i, th in enumerate(res.thresholds) if th == 40.0), 0)
        self.th_combo.setCurrentIndex(idx40)
        for i, m in enumerate(CHART_METHODS):              # 上位k%平均の名前に算出時の k を入れる
            self.method_combo.setItemText(i, method_label(m, res.topk_pcts))
        for cb in (self.src_combo, self.th_combo, self.method_combo):
            cb.blockSignals(False)
        self._show()
        msg = f"算出結果を保存しました。\n{path}\n\n類似スコアレポート出力で Excel にできます。"
        if res.target_text:
            msg += f"\n\n検索先: {res.target_text}"
        if res.skipped_sources:
            msg += (f"\n\n検索元にできなかった追跡ID（{res.need_text()}の採用画像が無いので飛ばした。ほかの検索元は算出した）:\n"
                    + "\n".join(res.skipped_sources))
        missing = [m for m in res.missing if m not in res.skipped_sources]
        if missing:
            msg += (f"\n\n比較対象フォルダに{res.need_text()}の採用画像が無い追跡ID（同一人物・検索元に入れていない）:\n"
                    + "\n".join(missing))
        QMessageBox.information(self, TITLE, msg)

    def _on_failed(self, msg: str) -> None:
        self._finish()
        self.status.setText("失敗しました")
        QMessageBox.critical(self, TITLE, f"エラーが発生しました:\n{msg}")

    # ---- 表示 ----
    def _show(self) -> None:
        res = self.result
        si, ti = self.src_combo.currentIndex(), self.th_combo.currentIndex()
        pair = self.rb_unit_pair.isChecked()
        self.method_combo.setEnabled(not pair)
        if res is None or si < 0 or ti < 0:
            return
        if pair:
            self._show_pairs(res, si, ti)
            return
        ks = res.topk_pcts
        self.figure.set_figure(preview_figure(res, si, ti, self.method_combo.currentData(), ks))
        rows = same_rank_rows(res, si, ti, ks)
        self.table.setColumnCount(1 + len(METHODS))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels(["同一人物の追跡ID"] + [f"{method_label(m, ks)}\nスコア（順位・差）" for m in METHODS])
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

    def _show_pairs(self, res: ScoreResult, si: int, ti: int) -> None:
        """画像ペア単位: 分布図は画像ペア 1 組ずつ、表は同一人物の追跡IDごとの画像ペアのまとめ（Excel のサマリと同じ値）。"""
        heads = ["同一人物の追跡ID", "組数", "最高", "中央値", "最低", "他人の最高との差", "最良の順位", "最悪の順位", "1 位の組数"]
        self.table.setColumnCount(len(heads))
        self.table.setHorizontalHeaderLabels(heads)
        if not res.has_pairs:
            self.figure.clear()
            self.table.setRowCount(0)
            self.status.setText("この算出結果には画像ペアのデータがありません（以前の版）。算出し直してください")
            return
        self.figure.set_figure(pair_preview_figure(res, si, ti))
        rows = pair_same_rows(res, si, ti)
        self.table.setRowCount(len(rows))
        for r, (label, st) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(label))
            vals = ["—"] * 8 if st is None else [
                f"{st.n:,}", f"{st.max:.3f}", f"{st.median:.3f}", f"{st.min:.3f}",
                "—" if math.isnan(st.diff) else f"{st.diff:+.3f}", f"{st.best_rank:,} 位", f"{st.worst_rank:,} 位", f"{st.n_first:,}"]
            for j, text in enumerate(vals, 1):
                it = QTableWidgetItem(text)
                if st is not None and j == 5 and not math.isnan(st.diff):
                    it.setForeground(Qt.darkGreen if st.diff >= 0 else Qt.red)
                if st is not None and j == 6:
                    it.setForeground(Qt.darkGreen if st.best_rank == 1 else Qt.red)
                self.table.setItem(r, j, it)
        self.table.resizeColumnsToContents()
