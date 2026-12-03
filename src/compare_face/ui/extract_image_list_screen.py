"""画像一覧画面。抽出画像分析画面の「画像一覧表示」から開く。集計した時点の比較対象フォルダ配下の追跡IDを 1 行 1 追跡IDで一覧にする
（カメラID・映像ファイル名・追跡ID・登場時間・追跡IDフォルダのパス・顔画像（全て）・外見画像（大きい順に最大 3 件））。
追跡IDフォルダのパス・顔画像・外見画像は右クリックでクリップボードにコピーできる（処理は core/report/extract_analysis.py）。"""
from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import QEvent, QMimeData, QPoint, QRect, QSize, Qt, QUrl
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDialog, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QLineEdit, QMenu, QPushButton, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core.report.extract_analysis import TrackRow
from ..core.report.gallery import format_ts
from .widgets import fixed_label

TITLE = "画像一覧"
HEADERS = ["カメラID", "動画ファイル名", "追跡ID", "登場時間", "追跡IDフォルダのパス", "外見画像", "顔画像"]
COL_PATH, COL_BODY, COL_FACE = 4, 5, 6
ALL = "(すべて)"
SORT_TIME = "登場時間の早い順"
SORT_ID = "カメラID・映像ファイル名・追跡ID の昇順"
FACE_SLOT = QSize(88, 88)    # 顔画像 1 枚の枠（余白込み）
BODY_SLOT = QSize(64, 128)   # 外見画像 1 枚の枠
GAP = 4
PIXMAP_CACHE_MAX = 3000
PATHS_ROLE = Qt.UserRole + 1


def _natural_key(s: str) -> tuple:
    return tuple((0, int(t), "") if t.isdigit() else (1, 0, t.lower()) for t in re.split(r"(\d+)", s) if t)


class _ThumbCache:
    """サムネイルの LRU キャッシュ（スクロールで見えた画像だけ読む）。"""

    def __init__(self):
        self._d: OrderedDict[tuple[str, int, int], QPixmap] = OrderedDict()

    def get(self, path: Path, size: QSize) -> QPixmap:
        key = (str(path), size.width(), size.height())
        pm = self._d.get(key)
        if pm is None:
            src = QPixmap(str(path))
            pm = src.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation) if not src.isNull() else QPixmap()
            self._d[key] = pm
            while len(self._d) > PIXMAP_CACHE_MAX:
                self._d.popitem(last=False)
        else:
            self._d.move_to_end(key)
        return pm


class _ThumbDelegate(QStyledItemDelegate):
    """セルに画像を横に並べて描く。画像のパス一覧は PATHS_ROLE に持つ。"""

    def __init__(self, slot: QSize, cache: _ThumbCache, parent=None):
        super().__init__(parent)
        self.slot = slot
        self.cache = cache

    def sizeHint(self, option, index) -> QSize:
        n = len(index.data(PATHS_ROLE) or [])
        return QSize(max(1, n) * (self.slot.width() + GAP), self.slot.height() + GAP)

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)  # 選択色などの背景
        paths = index.data(PATHS_ROLE) or []
        step = self.slot.width() + GAP
        inner = QSize(self.slot.width() - 4, self.slot.height() - 4)
        painter.save()
        painter.setClipRect(option.rect)  # セルの外にはみ出さない（セル外の画像は読み込まない）
        for i, p in enumerate(paths):
            x = option.rect.left() + GAP // 2 + i * step
            if x > option.rect.right():
                break
            pm = self.cache.get(p, inner)
            if pm.isNull():
                continue
            painter.drawPixmap(x + (self.slot.width() - pm.width()) // 2, option.rect.top() + (option.rect.height() - pm.height()) // 2, pm)
        painter.restore()

    def index_at(self, rect: QRect, pos: QPoint, n: int) -> int | None:
        """セルの表示矩形 rect の中の位置 pos にある画像の番号（無ければ None）。"""
        i = (pos.x() - rect.left() - GAP // 2) // (self.slot.width() + GAP)
        return int(i) if 0 <= i < n else None


class _ZoomView(QGraphicsView):
    """ホイールで拡大・縮小、ドラッグで移動できる画像表示。"""

    def __init__(self, pm: QPixmap):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.scene().addItem(QGraphicsPixmapItem(pm))
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.fit_mode = True

    def zoom(self, factor: float) -> None:
        self.fit_mode = False
        self.scale(factor, factor)

    def fit(self) -> None:
        self.fit_mode = True
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def actual(self) -> None:
        self.fit_mode = False
        self.resetTransform()

    def wheelEvent(self, e) -> None:
        self.zoom(1.25 if e.angleDelta().y() > 0 else 0.8)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self.fit_mode:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)


class ImageViewDialog(QDialog):
    """画像のモーダル表示（拡大・縮小・全体表示・等倍）。"""

    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{path.name}")
        self.resize(900, 800)
        pm = QPixmap(str(path))
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.view = _ZoomView(pm)
        for text, fn in (("拡大", lambda: self.view.zoom(1.25)), ("縮小", lambda: self.view.zoom(0.8)),
                         ("全体表示", self.view.fit), ("等倍", self.view.actual)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addWidget(QLabel(f"{pm.width()} x {pm.height()} px　{path}　（ホイール: 拡大・縮小 / ドラッグ: 移動）"), 1)
        root.addLayout(bar)
        root.addWidget(self.view, 1)
        self.view.fit()


class ImageListScreen(QWidget):
    def __init__(self, rows: list[TrackRow], gallery_dir: str):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.setWindowFlag(Qt.Window, True)
        self.resize(1300, 800)
        self._rows = rows
        self._cache = _ThumbCache()

        root = QVBoxLayout(self)
        title = QLabel(TITLE)
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        root.addWidget(title)
        root.addWidget(QLabel(f"比較対象フォルダ: {gallery_dir}"))

        # フィルタ・並び順
        frow = QHBoxLayout()
        frow.addWidget(fixed_label("カメラID:"))
        self.cam_combo = QComboBox()
        self.cam_combo.addItem(ALL)
        self.cam_combo.addItems(sorted({r.camera_id for r in rows}, key=_natural_key))
        frow.addWidget(self.cam_combo)
        frow.addWidget(fixed_label("動画ファイル名:"))
        self.video_combo = QComboBox()
        self.video_combo.addItem(ALL)
        self.video_combo.addItems(sorted({r.video_file for r in rows}, key=_natural_key))
        frow.addWidget(self.video_combo)
        frow.addWidget(fixed_label("追跡ID:"))
        self.track_edit = QLineEdit()
        self.track_edit.setPlaceholderText("部分一致")
        self.track_edit.setClearButtonEnabled(True)
        frow.addWidget(self.track_edit)
        frow.addWidget(fixed_label("並び順:"))
        self.sort_combo = QComboBox()
        self.sort_combo.addItems([SORT_TIME, SORT_ID])
        frow.addWidget(self.sort_combo)
        frow.addStretch()
        root.addLayout(frow)

        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_context_menu)
        self.face_delegate = _ThumbDelegate(FACE_SLOT, self._cache, self.table)
        self.body_delegate = _ThumbDelegate(BODY_SLOT, self._cache, self.table)
        self.table.setItemDelegateForColumn(COL_FACE, self.face_delegate)
        self.table.setItemDelegateForColumn(COL_BODY, self.body_delegate)
        self.table.viewport().installEventFilter(self)
        root.addWidget(self.table, 1)
        self.status = QLabel("")
        root.addWidget(self.status)

        self.cam_combo.currentIndexChanged.connect(self._refresh)
        self.video_combo.currentIndexChanged.connect(self._refresh)
        self.track_edit.textChanged.connect(self._refresh)
        self.sort_combo.currentIndexChanged.connect(self._refresh)
        self._shown: list[TrackRow] = []
        self._refresh()

    def _refresh(self) -> None:
        cam, video, tid = self.cam_combo.currentText(), self.video_combo.currentText(), self.track_edit.text().strip().lower()
        rows = [r for r in self._rows
                if (cam == ALL or r.camera_id == cam) and (video == ALL or r.video_file == video) and (not tid or tid in r.track_id.lower())]
        if self.sort_combo.currentText() == SORT_TIME:
            rows.sort(key=lambda r: (r.first_seconds, _natural_key(r.camera_id), _natural_key(r.video_file), _natural_key(r.track_id)))
        else:
            rows.sort(key=lambda r: (_natural_key(r.camera_id), _natural_key(r.video_file), _natural_key(r.track_id)))
        self._shown = rows
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            texts = [r.camera_id, r.video_file, r.track_id, format_ts(r.first_ts) if r.first_ts else "-", str(r.track_dir)]
            for c, t in enumerate(texts):
                self.table.setItem(i, c, QTableWidgetItem(t))
            for c, paths in ((COL_FACE, r.faces), (COL_BODY, r.bodies)):
                it = QTableWidgetItem("")
                it.setData(PATHS_ROLE, paths)
                self.table.setItem(i, c, it)
            self.table.setRowHeight(i, max(FACE_SLOT.height(), BODY_SLOT.height()) + GAP)
        for c in range(COL_PATH):
            self.table.resizeColumnToContents(c)
        self.table.setColumnWidth(COL_PATH, 360)
        for c, d in ((COL_FACE, self.face_delegate), (COL_BODY, self.body_delegate)):
            n = max((len(r.faces if c == COL_FACE else r.bodies) for r in rows), default=0)
            self.table.setColumnWidth(c, max(120, n * (d.slot.width() + GAP) + GAP))
        self.table.setUpdatesEnabled(True)
        self.status.setText(f"{len(rows)} / {len(self._rows)} 追跡ID")

    def eventFilter(self, obj, ev) -> bool:
        if obj is self.table.viewport() and ev.type() == QEvent.MouseButtonDblClick and ev.button() == Qt.LeftButton:
            pos = ev.position().toPoint()
            idx = self.table.indexAt(pos)
            if idx.isValid() and idx.row() < len(self._shown) and idx.column() in (COL_FACE, COL_BODY):
                r = self._shown[idx.row()]
                paths = r.faces if idx.column() == COL_FACE else r.bodies
                d = self.face_delegate if idx.column() == COL_FACE else self.body_delegate
                n = d.index_at(self.table.visualRect(idx), pos, len(paths))
                if n is not None:
                    ImageViewDialog(paths[n], self).exec()
                return True
        return super().eventFilter(obj, ev)

    def _on_context_menu(self, pos: QPoint) -> None:
        idx = self.table.indexAt(pos)
        if not idx.isValid() or idx.row() >= len(self._shown) or idx.column() < COL_PATH:
            return
        r, col = self._shown[idx.row()], idx.column()
        menu = QMenu(self)
        if col == COL_PATH:
            menu.addAction("追跡IDフォルダのパスをコピー", lambda: self._set_text(str(r.track_dir)))
        else:
            paths = r.faces if col == COL_FACE else r.bodies
            label = "顔画像" if col == COL_FACE else "外見画像"
            delegate = self.face_delegate if col == COL_FACE else self.body_delegate
            n = delegate.index_at(self.table.visualRect(idx), pos, len(paths))
            if n is not None:
                menu.addAction(f"この{label}をコピー", lambda: self._set_images([paths[n]]))
                menu.addAction(f"この{label}のパスをコピー", lambda: self._set_text(str(paths[n])))
            if paths:
                menu.addAction(f"{label}をすべてコピー（{len(paths)} 件）", lambda: self._set_images(paths))
                menu.addAction(f"{label}のパスをすべてコピー（{len(paths)} 件）", lambda: self._set_text("\n".join(map(str, paths))))
        if menu.actions():
            menu.exec(self.table.viewport().mapToGlobal(pos))

    def _set_text(self, text: str) -> None:
        QApplication.clipboard().setText(text)
        self.status.setText("クリップボードにコピーしました")

    def _set_images(self, paths: list[Path]) -> None:
        """画像（1 枚なら画像データ）とファイル（エクスプローラに貼り付け可能）をクリップボードに入れる。"""
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        if len(paths) == 1:
            img = QImage(str(paths[0]))
            if not img.isNull():
                mime.setImageData(img)
        QApplication.clipboard().setMimeData(mime)
        self.status.setText(f"クリップボードにコピーしました（{len(paths)} 件）")
