"""類似確率の 2 画面で共用する部品（別スレッド実行・matplotlib の埋め込み・追跡IDの全身画像 + 顔画像の一覧）。"""
from __future__ import annotations

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from ..core.similarity_prob.spec import TrackIndex, TrackKey


class FuncWorker(QThread):
    """fn(progress) を別スレッドで実行する。progress は文字列を渡すコールバック。"""
    progress = Signal(str)
    result = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self) -> None:
        try:
            self.result.emit(self.fn(self.progress.emit))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class FigureView(QWidget):
    """matplotlib の Figure を表示する。set_figure で差し替える。"""

    def __init__(self, min_height: int = 320):
        super().__init__()
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._canvas = None
        self.setMinimumHeight(min_height)

    def set_figure(self, fig) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        if self._canvas is not None:
            self._lay.removeWidget(self._canvas)
            self._canvas.deleteLater()
        self._canvas = FigureCanvasQTAgg(fig)
        self._lay.addWidget(self._canvas)
        if getattr(fig, "probe", None) is not None:      # クリックした位置の横軸の値で縦線と値を出す
            self._canvas.mpl_connect("button_press_event", self._on_click)

    def _on_click(self, ev) -> None:
        probe = getattr(ev.canvas.figure, "probe", None)
        if probe is None or ev.button != 1 or ev.inaxes not in (probe.ax1, probe.ax2) or ev.xdata is None:
            return
        probe.show(ev.xdata)
        ev.canvas.draw_idle()

    def clear(self) -> None:
        if self._canvas is not None:
            self._lay.removeWidget(self._canvas)
            self._canvas.deleteLater()
            self._canvas = None


class TrackImagesView(QWidget):
    """追跡ID 1 件の全身画像 + 顔画像を、時刻順に横へ並べて見せる（多いときは等間隔に間引く）。"""
    MAX_IMAGES = 40
    BODY_H, FACE_H = 170, 90

    def __init__(self, title: str = ""):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight: bold;")
        lay.addWidget(self.title)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setMinimumHeight(self.BODY_H + self.FACE_H + 50)
        lay.addWidget(self.area)

    def show_track(self, index: TrackIndex | None, key: TrackKey | None) -> None:
        inner = QWidget()
        row = QHBoxLayout(inner)
        row.setAlignment(Qt.AlignLeft)
        if index is None or key is None:
            self.title.setText("")
            self.area.setWidget(inner)
            return
        entries = index.entries_of(key)
        n = len(entries)
        if n > self.MAX_IMAGES:
            entries = [entries[round(i * (n - 1) / (self.MAX_IMAGES - 1))] for i in range(self.MAX_IMAGES)]
        self.title.setText(f"{key.label()}（採用画像 {n} 枚" + (f"、{len(entries)} 枚を表示）" if len(entries) < n else "）"))
        for e in entries:
            cell = QVBoxLayout()
            for path, h in ((e.body_path, self.BODY_H), (e.face_path, self.FACE_H)):
                lb = QLabel()
                lb.setAlignment(Qt.AlignCenter)
                pm = QPixmap(str(path)) if path else QPixmap()
                if pm.isNull():
                    lb.setText("（全身画像なし）" if path is None else "（読込不可）")
                    lb.setFixedSize(int(h * 0.6), h)
                else:
                    lb.setPixmap(pm.scaledToHeight(h, Qt.SmoothTransformation))
                cell.addWidget(lb)
            cap = QLabel(e.ts[-10:] if len(e.ts) > 10 else e.ts)
            cap.setAlignment(Qt.AlignCenter)
            cap.setStyleSheet("font-size: 9px; color: gray;")
            cell.addWidget(cap)
            row.addLayout(cell)
        self.area.setWidget(inner)
