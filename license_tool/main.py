"""Spectra License Generator — PyQt6 desktop tool for vendor use only.

Workflow:
  1. Customer emails you ``spectra_activation_request.json``.
  2. You drop the file onto the top panel — customer name/email and machine
     fingerprint auto-populate.
  3. You fill validity dates, max machines, features.
  4. Click "Generate License" — you get a ``.lic`` file to email back.

Every issued license is appended to ``customers.json`` for your records.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

from PyQt6.QtCore import Qt, QDate
from PyQt6.QtGui import QAction, QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDateEdit,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from generator import LicenseInput, append_history, build_payload, load_private_key, save_license, sign_payload


BASE_DIR = Path(__file__).resolve().parent
PRIVATE_KEY_PATH = BASE_DIR / "keys" / "private.pem"
HISTORY_PATH = BASE_DIR / "customers.json"
DEFAULT_OUTPUT_DIR = BASE_DIR / "out"
DEFAULT_DURATION_DAYS = 365
AVAILABLE_FEATURES = ["all"]


class DropZone(QFrame):
    """Accepts drag&drop of a single JSON request file. Emits via callback."""

    def __init__(self, on_file: callable):
        super().__init__()
        self._on_file = on_file
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        # Paper surface with a hairline — no stock iconography, no emoji.
        self.setStyleSheet(
            """
            QFrame {
                border: 1px dashed #C9C5BB;
                border-radius: 7px;
                background: #F4F1EA;
                min-height: 84px;
            }
            QFrame[active="true"] {
                border-color: #E28165;
                background: #FBEAE4;
            }
            QLabel {
                color: #5A5A62;
                font-family: "IBM Plex Mono", "Menlo", monospace;
                font-size: 11px;
                letter-spacing: 0.08em;
                text-transform: uppercase;
            }
            """
        )
        layout = QVBoxLayout(self)
        self.label = QLabel("DROP spectra_activation_request.json\nOR CLICK TO SELECT")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.label)
        self.mousePressEvent = self._browse  # type: ignore[assignment]

    def _browse(self, _event):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select request JSON", "", "JSON files (*.json);;All files (*)"
        )
        if path:
            self._on_file(Path(path))

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setProperty("active", True)
            self.style().unpolish(self)
            self.style().polish(self)

    def dragLeaveEvent(self, _event):
        self.setProperty("active", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            self._on_file(Path(urls[0].toLocalFile()))
        self.setProperty("active", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_loaded(self, summary: str):
        self.label.setText(summary.upper())
        self.setProperty("active", True)
        self.style().unpolish(self)
        self.style().polish(self)


class LicenseToolWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spectra License Generator")
        self.resize(580, 680)
        # Global app stylesheet — paper surface, IBM Plex, coral accent only on CTA.
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #F8F5EE;
                color: #0A0A0B;
                font-family: "IBM Plex Sans", "-apple-system", "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QLabel[eyebrow="true"] {
                color: #5A5A62;
                font-family: "IBM Plex Mono", "Menlo", monospace;
                font-size: 10px;
                letter-spacing: 0.14em;
                text-transform: uppercase;
                padding-top: 6px;
            }
            QLabel[hero="true"] {
                font-family: "IBM Plex Serif", Georgia, serif;
                font-size: 24px;
                font-weight: 400;
                letter-spacing: -0.01em;
                padding-bottom: 2px;
            }
            QLineEdit, QDateEdit, QSpinBox {
                background: #FCFAF4;
                border: 1px solid #BFB9AA;
                border-radius: 5px;
                padding: 6px 10px;
                min-height: 22px;
                selection-background-color: #E28165;
                selection-color: white;
            }
            QLineEdit:focus, QDateEdit:focus, QSpinBox:focus {
                border-color: #5A5A62;
                outline: none;
            }
            QCheckBox {
                color: #0A0A0B;
                font-family: "IBM Plex Mono", monospace;
                font-size: 11px;
                letter-spacing: 0.08em;
                text-transform: uppercase;
            }
            QMenuBar { background: #F8F5EE; border-bottom: 1px solid #E8E3D5; }
            QMenuBar::item:selected { background: #ECE7D8; }
            """
        )

        self._request: dict | None = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(12)
        root.setContentsMargins(28, 24, 28, 24)

        # Hero: serif wordmark with coral photon dot
        hero = QLabel('<span style="font-family:IBM Plex Serif;">Spectra<span style="color:#E28165;">.</span></span>'
                      '<span style="font-family:IBM Plex Mono; color:#5A5A62; font-size:10px; letter-spacing:0.14em;">  LICENSE GENERATOR</span>')
        hero.setProperty("hero", True)
        hero.setTextFormat(Qt.TextFormat.RichText)
        root.addWidget(hero)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet("color: #E8E3D5; background: #E8E3D5; max-height: 1px; min-height: 1px;")
        root.addWidget(divider)
        root.addSpacing(6)

        # --- 1. Request file drop zone ---
        eyebrow1 = QLabel("STEP 01 · ACTIVATION REQUEST")
        eyebrow1.setProperty("eyebrow", True)
        root.addWidget(eyebrow1)
        self.drop = DropZone(self._load_request)
        root.addWidget(self.drop)

        self.request_info = QLabel("")
        self.request_info.setStyleSheet(
            "color: #5A5A62; font-family: 'IBM Plex Mono', monospace; font-size: 11px; padding-top: 4px;"
        )
        self.request_info.setWordWrap(True)
        root.addWidget(self.request_info)

        root.addSpacing(10)

        # --- 2. License form ---
        eyebrow2 = QLabel("STEP 02 · LICENSE DATA")
        eyebrow2.setProperty("eyebrow", True)
        root.addWidget(eyebrow2)
        form = QFormLayout()
        form.setSpacing(8)

        self.name_input = QLineEdit()
        self.email_input = QLineEdit()
        self.org_input = QLineEdit()

        self.valid_from = QDateEdit()
        self.valid_from.setCalendarPopup(True)
        self.valid_from.setDate(QDate.currentDate())
        self.valid_from.setDisplayFormat("yyyy-MM-dd")

        self.valid_until = QDateEdit()
        self.valid_until.setCalendarPopup(True)
        self.valid_until.setDate(QDate.currentDate().addDays(DEFAULT_DURATION_DAYS))
        self.valid_until.setDisplayFormat("yyyy-MM-dd")

        self.max_machines = QSpinBox()
        self.max_machines.setMinimum(1)
        self.max_machines.setMaximum(50)
        self.max_machines.setValue(1)

        self.feature_boxes: dict[str, QCheckBox] = {}
        features_row = QHBoxLayout()
        for feat in AVAILABLE_FEATURES:
            cb = QCheckBox(feat)
            if feat == "all":
                cb.setChecked(True)
            self.feature_boxes[feat] = cb
            features_row.addWidget(cb)
        features_row.addStretch(1)
        features_widget = QWidget()
        features_widget.setLayout(features_row)

        form.addRow("Full name:", self.name_input)
        form.addRow("Email:", self.email_input)
        form.addRow("Organization:", self.org_input)
        form.addRow("Valid from:", self.valid_from)
        form.addRow("Valid until:", self.valid_until)
        form.addRow("Max PCs:", self.max_machines)
        form.addRow("Features:", features_widget)
        root.addLayout(form)

        # --- 3. Generate button (coral — the only photon on this surface) ---
        root.addStretch(1)
        self.generate_btn = QPushButton("Generate license  ›")
        self.generate_btn.setStyleSheet(
            "QPushButton { padding: 10px 18px; font-family: 'IBM Plex Sans'; font-weight: 500;"
            " font-size: 13px; background: #E28165; color: white; border: 1px solid #C46950;"
            " border-radius: 6px; letter-spacing: 0.01em; }"
            "QPushButton:hover { background: #D6755A; }"
            "QPushButton:pressed { background: #C46950; }"
            "QPushButton:disabled { background: #D4CEBF; color: #8C887E; border-color: #C9C4B3; }"
        )
        self.generate_btn.clicked.connect(self._generate)
        self.generate_btn.setEnabled(False)
        root.addWidget(self.generate_btn)

        # --- Menu bar ---
        file_menu = self.menuBar().addMenu("File")
        open_action = QAction("Open request…", self)
        open_action.triggered.connect(lambda: self.drop._browse(None))
        file_menu.addAction(open_action)

        history_action = QAction("Show license history", self)
        history_action.triggered.connect(self._show_history)
        file_menu.addAction(history_action)

        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    # ---- slots ----
    def _load_request(self, path: Path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, "Error", f"Cannot read file: {exc}")
            return

        if data.get("product") != "spectra":
            QMessageBox.warning(
                self, "Warning", f"Unexpected product: {data.get('product')!r}"
            )

        if not data.get("fingerprint"):
            QMessageBox.critical(self, "Error", "File does not contain a fingerprint.")
            return

        self._request = data
        self.drop.set_loaded(f"Loaded: {path.name}")

        requester = data.get("requested_by", {}) or {}
        self.name_input.setText(requester.get("name", ""))
        self.email_input.setText(requester.get("email", ""))
        self.org_input.setText(requester.get("organization") or "")

        fp = data["fingerprint"]
        host = data.get("hostname") or "?"
        platform_name = data.get("platform") or "?"
        requested_at = data.get("requested_at") or "?"
        self.request_info.setText(
            f"Machine: {host} ({platform_name})   "
            f"Fingerprint: {fp[:24]}…\n"
            f"Requested: {requested_at}"
        )
        self.generate_btn.setEnabled(True)

    def _collect_input(self) -> LicenseInput | None:
        assert self._request is not None
        name = self.name_input.text().strip()
        email = self.email_input.text().strip()
        if not name or not email:
            QMessageBox.warning(self, "Missing fields", "Name and email are required.")
            return None
        valid_from: date = self.valid_from.date().toPyDate()
        valid_until: date = self.valid_until.date().toPyDate()
        if valid_until < valid_from:
            QMessageBox.warning(
                self, "Invalid dates", "'Valid until' must be on or after 'Valid from'."
            )
            return None
        features = [k for k, cb in self.feature_boxes.items() if cb.isChecked()] or ["all"]
        return LicenseInput(
            customer_name=name,
            customer_email=email,
            customer_organization=self.org_input.text().strip() or None,
            machine_fingerprint=self._request["fingerprint"],
            valid_from=valid_from,
            valid_until=valid_until,
            max_machines=self.max_machines.value(),
            features=features,
        )

    def _generate(self):
        if not PRIVATE_KEY_PATH.exists():
            QMessageBox.critical(
                self,
                "Private key missing",
                f"{PRIVATE_KEY_PATH} not found.\nRun 'python setup_keys.py' first.",
            )
            return

        req = self._collect_input()
        if req is None:
            return

        try:
            private_key = load_private_key(PRIVATE_KEY_PATH)
            payload = build_payload(req)
            pem_text = sign_payload(payload, private_key)
        except Exception as exc:  # noqa: BLE001 — surface any signing error to the user
            QMessageBox.critical(self, "Signing error", str(exc))
            return

        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        default_path = save_license(pem_text, DEFAULT_OUTPUT_DIR, req.customer_name)

        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save license file",
            str(default_path),
            "License files (*.lic);;All files (*)",
        )
        if out_path:
            final_path = Path(out_path)
            final_path.write_text(pem_text, encoding="utf-8")
            if final_path != default_path and default_path.exists():
                default_path.unlink()
        else:
            final_path = default_path

        append_history(payload, HISTORY_PATH)

        QMessageBox.information(
            self,
            "License generated",
            f"License saved to:\n{final_path}\n\n"
            f"ID: {payload['license_id']}\n"
            f"Valid: {payload['valid_from']} → {payload['valid_until']}",
        )

    def _show_history(self):
        if not HISTORY_PATH.exists():
            QMessageBox.information(self, "History", "No licenses issued yet.")
            return
        try:
            data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, "Error", f"Cannot read history: {exc}")
            return
        if not data:
            QMessageBox.information(self, "History", "No licenses issued yet.")
            return
        lines = [
            f"• {e['customer'].get('name', '?')} ({e['customer'].get('email', '?')}) "
            f"→ {e['valid_from']} … {e['valid_until']}  "
            f"[{e['license_id'][:8]}]"
            for e in data[-20:]
        ]
        QMessageBox.information(
            self, f"Last {len(lines)} licenses", "\n".join(lines)
        )


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Spectra License Generator")
    window = LicenseToolWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
