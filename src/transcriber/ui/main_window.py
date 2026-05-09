"""Main PySide6 window: live transcript + speaker/source chips + manual labelling.

This is intentionally compact — the goal is to prove the data flow from capture
to UI. Polishing (sources tab, search, export) is deferred.
"""

from __future__ import annotations

import sys
from typing import Optional

from ..models import SourceKind, StreamSource, Utterance
from ..pipeline import Pipeline


def _source_chip(utt: Utterance) -> str:
    s = utt.source
    if s.kind == SourceKind.MIC_PERSON:
        return "[in-person]"
    if s.kind == SourceKind.VIDEO:
        return f"[video: {s.title or s.app or 'unknown'}]"
    if s.kind == SourceKind.CALL:
        return f"[call: {s.app or ''}]"
    if s.kind == SourceKind.MUSIC:
        return f"[music: {s.title or s.app or ''}]"
    if s.kind == SourceKind.OTHER:
        return f"[{s.app or 'other'}]"
    return "[unknown]"


def run_app() -> int:
    from PySide6.QtCore import QObject, Qt, Signal
    from PySide6.QtWidgets import (
        QApplication,
        QHBoxLayout,
        QInputDialog,
        QLabel,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    class _UtteranceBus(QObject):
        emitted = Signal(object)

    class MainWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Desktop Audio Transcriber")
            self.resize(900, 600)

            self._bus = _UtteranceBus()
            self._bus.emitted.connect(self._on_utterance)

            self.list = QListWidget()
            self.list.itemDoubleClicked.connect(self._rename_speaker)

            self.start_btn = QPushButton("Start listening")
            self.start_btn.clicked.connect(self._toggle)
            self.status = QLabel("Idle. Press Start to begin capturing.")

            top = QHBoxLayout()
            top.addWidget(self.start_btn)
            top.addStretch(1)
            top.addWidget(self.status)

            layout = QVBoxLayout()
            layout.addLayout(top)
            layout.addWidget(self.list, 1)

            container = QWidget()
            container.setLayout(layout)
            self.setCentralWidget(container)

            self.pipeline: Optional[Pipeline] = None

        # --- pipeline glue --------------------------------------------------

        def _toggle(self) -> None:
            if self.pipeline is None:
                self.pipeline = Pipeline(sink=self._sink)
                self.pipeline.start()
                self.start_btn.setText("Stop")
                self.status.setText("Listening… mic + system audio.")
            else:
                self.pipeline.stop()
                self.pipeline = None
                self.start_btn.setText("Start listening")
                self.status.setText("Stopped.")

        def _sink(self, utt: Utterance) -> None:
            # Called from the pipeline worker thread; hop to the UI thread.
            self._bus.emitted.emit(utt)

        def _on_utterance(self, utt: Utterance) -> None:
            speaker_label = utt.speaker.display_name or f"({utt.speaker.id})"
            stream_tag = "MIC" if utt.stream is StreamSource.MIC else "SYS"
            chip = _source_chip(utt)
            text = f"[{utt.t_start:7.2f}s] {stream_tag} {chip} {speaker_label}: {utt.text}"
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, utt.speaker.id)
            if utt.needs_user_label:
                item.setForeground(Qt.darkYellow)
            self.list.addItem(item)
            self.list.scrollToBottom()

        def _rename_speaker(self, item: QListWidgetItem) -> None:
            speaker_id = item.data(Qt.UserRole)
            if not speaker_id or self.pipeline is None:
                return
            new_name, ok = QInputDialog.getText(self, "Rename speaker", "Display name:")
            if ok and new_name.strip():
                self.pipeline.speakers.rename(speaker_id, new_name.strip())
                self.status.setText(f"Renamed {speaker_id} → {new_name.strip()}")

        def closeEvent(self, event) -> None:  # noqa: D401
            if self.pipeline is not None:
                self.pipeline.stop()
            super().closeEvent(event)

    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()
