"""PySide6 theme engine driven by ``ui_tokens`` OKLCH palettes."""
from __future__ import annotations

from typing import Optional, Tuple

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPalette, QPen
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QWidget

from ui_tokens import (
    DEFAULT_THEME,
    MONO_FONT_CANDIDATES,
    PALETTES,
    TYPE_SCALE,
    UI_FONT_CANDIDATES,
    Palette,
    palette_for,
)


def _first_available_family(candidates: Tuple[str, ...], installed: set, fallback: str) -> str:
    for family in candidates:
        if family in installed:
            return family
    return fallback


def resolve_font_families(app: Optional[QApplication] = None) -> Tuple[str, str]:
    """Resolve real installed UI (CJK-capable) and monospace font families."""
    installed = set(QFontDatabase.families())
    default_ui = QFontDatabase.systemFont(QFontDatabase.GeneralFont).family() or "Sans Serif"
    default_mono = QFontDatabase.systemFont(QFontDatabase.FixedFont).family() or "Monospace"
    ui_font = _first_available_family(UI_FONT_CANDIDATES, installed, default_ui)
    mono_font = _first_available_family(MONO_FONT_CANDIDATES, installed, default_mono)
    return ui_font, mono_font


def repolish(widget: QWidget) -> None:
    """Re-apply QSS rules after mutating a dynamic Qt property."""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def _pt(key: str, scale: float) -> int:
    return max(7, round(TYPE_SCALE[key] * scale))


def build_stylesheet(
    p: Palette,
    ui_font: str,
    mono_font: str,
    font_scale: float = 1.0,
) -> str:
    """Generate the complete QSS stylesheet for one :class:`Palette`."""
    s_display = _pt("display", font_scale)
    s_title = _pt("title", font_scale)
    s_heading = _pt("heading", font_scale)
    s_body = _pt("body", font_scale)
    s_label = _pt("label", font_scale)
    s_micro = _pt("micro", font_scale)

    return f"""
    * {{
        font-family: "{ui_font}", "Microsoft JhengHei UI", "PingFang TC", "Noto Sans CJK TC", sans-serif;
        outline: none;
    }}

    QMainWindow, QDialog {{
        background-color: {p.canvas};
        color: {p.ink};
    }}

    QWidget {{
        color: {p.ink};
        font-size: {s_body}pt;
    }}

    QScrollArea, QScrollArea > QWidget > QWidget {{
        background-color: transparent;
        border: none;
    }}

    /* Structural surfaces */
    QFrame[surface="canvas"] {{
        background-color: {p.canvas};
    }}
    QFrame[topbar="true"] {{
        background-color: {p.canvas};
        border-bottom: 1px solid {p.border_subtle};
    }}
    QFrame[sidebar="true"] {{
        background-color: {p.canvas};
        border-right: 1px solid {p.border_subtle};
    }}
    QFrame[drawer="true"] {{
        background-color: {p.canvas};
        border-top: 1px solid {p.border_subtle};
    }}
    QFrame[footer="true"] {{
        background-color: {p.surface};
        border-top: 1px solid {p.border_subtle};
    }}
    QFrame[card="true"] {{
        background-color: {p.surface};
        border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    QFrame[inset="true"] {{
        background-color: {p.raised};
        border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    QFrame[dropzone="true"] {{
        background-color: {p.raised};
        border: 1px dashed {p.border};
        border-radius: 8px;
    }}
    QFrame[dropzone="true"][dragactive="true"] {{
        background-color: {p.accent_soft};
        border: 1px dashed {p.accent};
    }}
    QFrame[hairline="true"] {{
        background-color: {p.border_subtle};
        max-height: 1px;
        min-height: 1px;
    }}

    /* Banners */
    QFrame[banner="true"] {{
        background-color: {p.raised};
        border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    QFrame[banner="true"][kind="ok"] {{
        background-color: {p.ok_soft};
        border-color: {p.ok};
    }}
    QFrame[banner="true"][kind="warn"] {{
        background-color: {p.warn_soft};
        border-color: {p.warn};
    }}
    QFrame[banner="true"][kind="error"] {{
        background-color: {p.danger_soft};
        border-color: {p.danger};
    }}
    QFrame[banner="true"][kind="info"] {{
        background-color: {p.accent_soft};
        border-color: {p.accent};
    }}

    /* Typography roles */
    QLabel {{
        background-color: transparent;
        color: {p.ink};
    }}
    QLabel[role="display"] {{
        font-size: {s_display}pt;
        font-weight: 700;
        color: {p.ink};
    }}
    QLabel[role="title"] {{
        font-size: {s_title}pt;
        font-weight: 700;
        color: {p.ink};
    }}
    QLabel[role="heading"] {{
        font-size: {s_heading}pt;
        font-weight: 700;
        color: {p.ink};
    }}
    QLabel[role="strong"] {{
        font-size: {s_body}pt;
        font-weight: 700;
        color: {p.ink};
    }}
    QLabel[role="muted"] {{
        font-size: {s_label}pt;
        color: {p.ink_muted};
    }}
    QLabel[role="faint"] {{
        font-size: {s_label}pt;
        color: {p.ink_faint};
    }}
    QLabel[role="micro"] {{
        font-size: {s_micro}pt;
        color: {p.ink_faint};
    }}
    QLabel[role="mono"] {{
        font-family: "{mono_font}", "Cascadia Mono", "Consolas", monospace;
        font-size: {s_label}pt;
        color: {p.ink};
    }}
    QLabel[role="mono_strong"] {{
        font-family: "{mono_font}", "Cascadia Mono", "Consolas", monospace;
        font-size: {s_title}pt;
        font-weight: 700;
        color: {p.ink};
    }}
    QLabel[role="mono_muted"] {{
        font-family: "{mono_font}", "Cascadia Mono", "Consolas", monospace;
        font-size: {s_label}pt;
        color: {p.ink_muted};
    }}
    QLabel[role="mono_micro"] {{
        font-family: "{mono_font}", "Cascadia Mono", "Consolas", monospace;
        font-size: {s_micro}pt;
        color: {p.ink_faint};
    }}
    QLabel[role="ok"] {{
        font-size: {s_label}pt;
        font-weight: 700;
        color: {p.ok};
    }}
    QLabel[role="warn"] {{
        font-size: {s_label}pt;
        font-weight: 700;
        color: {p.warn};
    }}
    QLabel[role="danger"] {{
        font-size: {s_label}pt;
        font-weight: 700;
        color: {p.danger};
    }}
    QLabel[role="accent"] {{
        font-size: {s_label}pt;
        font-weight: 700;
        color: {p.accent};
    }}
    QLabel[role="info"] {{
        font-size: {s_label}pt;
        font-weight: 700;
        color: {p.info};
    }}

    /* Badges & chips */
    QLabel[badge="beta"] {{
        background-color: {p.warn_soft};
        color: {p.warn};
        border-radius: 4px;
        padding: 1px 6px;
        font-size: {s_micro}pt;
        font-weight: 700;
    }}
    QLabel[badge="ok"] {{
        background-color: {p.ok_soft};
        color: {p.ok};
        border-radius: 4px;
        padding: 2px 7px;
        font-size: {s_micro}pt;
        font-weight: 700;
    }}
    QLabel[badge="warn"] {{
        background-color: {p.warn_soft};
        color: {p.warn};
        border-radius: 4px;
        padding: 2px 7px;
        font-size: {s_micro}pt;
        font-weight: 700;
    }}
    QLabel[badge="danger"] {{
        background-color: {p.danger_soft};
        color: {p.danger};
        border-radius: 4px;
        padding: 2px 7px;
        font-size: {s_micro}pt;
        font-weight: 700;
    }}
    QLabel[badge="accent"] {{
        background-color: {p.accent_soft};
        color: {p.accent};
        border-radius: 4px;
        padding: 2px 7px;
        font-size: {s_micro}pt;
        font-weight: 700;
    }}

    /* Standard & Variant Buttons */
    QPushButton {{
        background-color: {p.raised};
        color: {p.ink};
        border: 1px solid {p.border};
        border-radius: 7px;
        padding: 5px 12px;
        font-size: {s_body}pt;
    }}
    QPushButton:hover {{
        background-color: {p.overlay};
        border-color: {p.border_strong};
    }}
    QPushButton:pressed {{
        background-color: {p.surface};
    }}
    QPushButton:focus {{
        border-color: {p.focus};
    }}
    QPushButton:disabled {{
        background-color: {p.surface};
        color: {p.ink_faint};
        border-color: {p.border_subtle};
    }}

    QPushButton[variant="primary"] {{
        background-color: {p.accent};
        color: {p.ink_on_accent};
        border: 1px solid {p.accent};
        font-weight: 700;
        padding: 6px 16px;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {p.accent_hover};
        border-color: {p.accent_hover};
    }}
    QPushButton[variant="primary"]:pressed {{
        background-color: {p.accent_pressed};
        border-color: {p.accent_pressed};
    }}
    QPushButton[variant="primary"]:disabled {{
        background-color: {p.overlay};
        color: {p.ink_faint};
        border-color: {p.border_subtle};
    }}

    QPushButton[variant="danger"] {{
        background-color: {p.raised};
        color: {p.danger};
        border: 1px solid {p.border};
        font-weight: 600;
        padding: 6px 14px;
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: {p.danger_soft};
        border-color: {p.danger};
    }}
    QPushButton[variant="danger"]:disabled {{
        background-color: {p.surface};
        color: {p.ink_faint};
        border-color: {p.border_subtle};
    }}

    QPushButton[variant="ghost"] {{
        background-color: transparent;
        color: {p.ink_muted};
        border: 1px solid transparent;
        padding: 4px 9px;
        font-size: {s_label}pt;
    }}
    QPushButton[variant="ghost"]:hover {{
        background-color: {p.overlay};
        color: {p.ink};
        border-color: {p.border_subtle};
    }}
    QPushButton[variant="ghost"][active="true"] {{
        background-color: {p.accent_soft};
        color: {p.accent};
        border-color: {p.accent};
        font-weight: 700;
    }}
    QPushButton[variant="ghost"]:disabled {{
        color: {p.ink_faint};
    }}

    QPushButton[variant="link"] {{
        background-color: transparent;
        color: {p.accent};
        border: none;
        padding: 2px 4px;
        font-size: {s_label}pt;
        font-weight: 600;
    }}
    QPushButton[variant="link"]:hover {{
        text-decoration: underline;
    }}

    /* Sidebar Navigation */
    QPushButton[variant="nav"] {{
        background-color: transparent;
        color: {p.ink_muted};
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 7px 10px;
        text-align: left;
        font-size: {s_body}pt;
    }}
    QPushButton[variant="nav"]:hover {{
        background-color: {p.overlay};
        color: {p.ink};
    }}
    QPushButton[variant="nav"][active="true"] {{
        background-color: {p.accent_soft};
        color: {p.ink};
        border: 1px solid {p.accent};
        font-weight: 700;
    }}

    /* Segmented Control */
    QFrame[segcontainer="true"] {{
        background-color: {p.raised};
        border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    QPushButton[variant="segment"] {{
        background-color: transparent;
        color: {p.ink_muted};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 4px 11px;
        font-size: {s_label}pt;
        font-weight: 500;
    }}
    QPushButton[variant="segment"]:hover {{
        color: {p.ink};
        background-color: {p.overlay};
    }}
    QPushButton[variant="segment"][active="true"] {{
        background-color: {p.accent};
        color: {p.ink_on_accent};
        border-color: {p.accent};
        font-weight: 700;
    }}
    QPushButton[variant="segment"]:disabled {{
        color: {p.ink_faint};
    }}

    /* Pill / Status Pill / Filter Pill */
    QPushButton[variant="pill"] {{
        background-color: {p.raised};
        color: {p.ink};
        border: 1px solid {p.border_subtle};
        border-radius: 12px;
        padding: 3px 10px;
        font-size: {s_label}pt;
        font-family: "{mono_font}", "Cascadia Mono", "Consolas", monospace;
    }}
    QPushButton[variant="pill"]:hover {{
        border-color: {p.accent};
    }}
    QPushButton[variant="pill"][status="ok"] {{
        border-color: {p.ok};
    }}
    QPushButton[variant="pill"][status="warn"] {{
        border-color: {p.warn};
    }}
    QPushButton[variant="pill"][status="error"] {{
        border-color: {p.danger};
    }}

    QPushButton[variant="filter"] {{
        background-color: transparent;
        color: {p.ink_muted};
        border: 1px solid transparent;
        border-radius: 11px;
        padding: 2px 9px;
        font-size: {s_micro}pt;
    }}
    QPushButton[variant="filter"]:hover {{
        background-color: {p.overlay};
        color: {p.ink};
    }}
    QPushButton[variant="filter"][active="true"] {{
        background-color: {p.raised};
        color: {p.ink};
        border-color: {p.border};
        font-weight: 700;
    }}

    /* Preset Cards on Home */
    QPushButton[variant="preset"] {{
        background-color: {p.raised};
        color: {p.ink};
        border: 1px solid {p.border_subtle};
        border-radius: 8px;
        padding: 4px 8px;
        text-align: left;
    }}
    QPushButton[variant="preset"]:hover {{
        border-color: {p.border_strong};
        background-color: {p.overlay};
    }}
    QPushButton[variant="preset"][active="true"] {{
        background-color: {p.accent_soft};
        border: 1px solid {p.accent};
        color: {p.ink};
    }}

    /* Inputs */
    QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {p.raised};
        color: {p.ink};
        border: 1px solid {p.border};
        border-radius: 6px;
        padding: 4px 8px;
        selection-background-color: {p.selection_bg};
        selection-color: {p.selection_ink};
        font-size: {s_body}pt;
    }}
    QLineEdit[mono="true"], QPlainTextEdit[mono="true"], QComboBox[mono="true"], QSpinBox, QDoubleSpinBox {{
        font-family: "{mono_font}", "Cascadia Mono", "Consolas", monospace;
    }}
    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
    QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border-color: {p.focus};
    }}
    QLineEdit:disabled, QPlainTextEdit:disabled, QComboBox:disabled,
    QSpinBox:disabled, QDoubleSpinBox:disabled {{
        background-color: {p.surface};
        color: {p.ink_faint};
        border-color: {p.border_subtle};
    }}
    QLineEdit[invalid="true"] {{
        background-color: {p.danger_soft};
        border-color: {p.danger};
    }}

    QComboBox::drop-down {{
        border: none;
        width: 20px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p.raised};
        color: {p.ink};
        border: 1px solid {p.border};
        selection-background-color: {p.selection_bg};
        selection-color: {p.selection_ink};
    }}

    /* Checkboxes & Radios */
    QCheckBox, QRadioButton {{
        spacing: 7px;
        color: {p.ink};
        font-size: {s_body}pt;
        background-color: transparent;
    }}
    QCheckBox:disabled, QRadioButton:disabled {{
        color: {p.ink_faint};
    }}

    /* Sliders */
    QSlider::groove:horizontal {{
        height: 5px;
        background: {p.track};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {p.accent};
        border: 1px solid {p.accent};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 7px;
    }}
    QSlider::handle:horizontal:disabled {{
        background: {p.ink_faint};
        border-color: {p.ink_faint};
    }}

    /* Progress bars */
    QProgressBar {{
        background-color: {p.track};
        border: none;
        border-radius: 3px;
        max-height: 6px;
        min-height: 6px;
        text-align: center;
        color: transparent;
    }}
    QProgressBar::chunk {{
        background-color: {p.accent};
        border-radius: 3px;
    }}
    QProgressBar[status="ok"]::chunk {{
        background-color: {p.ok};
    }}
    QProgressBar[status="warn"]::chunk {{
        background-color: {p.warn};
    }}
    QProgressBar[status="error"]::chunk {{
        background-color: {p.danger};
    }}
    QProgressBar[thin="true"] {{
        max-height: 4px;
        min-height: 4px;
        border-radius: 2px;
    }}

    /* Lists & Trees */
    QTreeWidget, QListWidget {{
        background-color: {p.raised};
        alternate-background-color: {p.surface};
        color: {p.ink};
        border: 1px solid {p.border_subtle};
        border-radius: 8px;
        selection-background-color: {p.selection_bg};
        selection-color: {p.selection_ink};
        font-size: {s_body}pt;
    }}
    QTreeWidget::item, QListWidget::item {{
        padding: 4px 6px;
        border-bottom: 1px solid {p.border_subtle};
    }}
    QHeaderView::section {{
        background-color: {p.surface};
        color: {p.ink_muted};
        border: none;
        border-bottom: 1px solid {p.border_subtle};
        padding: 5px 8px;
        font-size: {s_label}pt;
        font-weight: 700;
    }}

    /* Tabs (inside Settings) */
    QTabWidget::pane {{
        border: 1px solid {p.border_subtle};
        border-radius: 8px;
        background-color: {p.surface};
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {p.ink_muted};
        border: 1px solid transparent;
        border-bottom: none;
        padding: 7px 14px;
        font-size: {s_body}pt;
        margin-right: 4px;
        border-top-left-radius: 7px;
        border-top-right-radius: 7px;
    }}
    QTabBar::tab:hover {{
        color: {p.ink};
        background-color: {p.overlay};
    }}
    QTabBar::tab:selected {{
        background-color: {p.surface};
        color: {p.ink};
        border-color: {p.border_subtle};
        font-weight: 700;
    }}

    /* Splitter & Scrollbars */
    QSplitter::handle {{
        background-color: {p.border_subtle};
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 9px;
        margin: 0px;
    }}
    QScrollBar::handle:vertical {{
        background: {p.border};
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p.border_strong};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 9px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p.border};
        border-radius: 4px;
        min-width: 24px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
        width: 0px;
    }}

    QToolTip {{
        background-color: {p.raised};
        color: {p.ink};
        border: 1px solid {p.border};
        padding: 4px 8px;
        font-size: {s_label}pt;
    }}
    """


class _WorkstationStyle(QProxyStyle):
    """Fusion proxy rendering crisp checkboxes across dark and light palettes."""

    def __init__(self, palette: Palette):
        super().__init__("Fusion")
        self.palette = palette

    def drawPrimitive(self, element, option, painter: QPainter, widget=None) -> None:
        if element == QStyle.PE_IndicatorCheckBox:
            p: Palette = self.palette
            checked = bool(option.state & QStyle.State_On)
            indeterminate = bool(option.state & QStyle.State_NoChange)
            enabled = bool(option.state & QStyle.State_Enabled)
            hovered = bool(option.state & QStyle.State_MouseOver)

            rect = QRectF(option.rect).adjusted(1.5, 1.5, -1.5, -1.5)
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing, True)

            if not enabled:
                fill = QColor(p.surface)
                border = QColor(p.border_subtle)
            elif checked or indeterminate:
                fill = QColor(p.accent_hover if hovered else p.accent)
                border = fill
            else:
                fill = QColor(p.raised)
                border = QColor(p.accent if hovered else p.border_strong)

            painter.setBrush(fill)
            painter.setPen(QPen(border, 1.4))
            painter.drawRoundedRect(rect, 3.5, 3.5)

            if checked:
                pen = QPen(QColor(p.ink_on_accent if enabled else p.ink_faint), 1.9)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                painter.setPen(pen)
                w, h = rect.width(), rect.height()
                x0, y0 = rect.left(), rect.top()
                painter.drawPolyline(
                    [
                        QPointF(x0 + w * 0.22, y0 + h * 0.53),
                        QPointF(x0 + w * 0.43, y0 + h * 0.74),
                        QPointF(x0 + w * 0.78, y0 + h * 0.28),
                    ]
                )
            elif indeterminate:
                pen = QPen(QColor(p.ink_on_accent if enabled else p.ink_faint), 1.8)
                pen.setCapStyle(Qt.RoundCap)
                painter.setPen(pen)
                cy = rect.center().y()
                painter.drawLine(
                    QPointF(rect.left() + rect.width() * 0.25, cy),
                    QPointF(rect.right() - rect.width() * 0.25, cy),
                )

            painter.restore()
            return
        super().drawPrimitive(element, option, painter, widget)


class ThemeManager(QObject):
    """Owns the active :class:`Palette`, fonts, and live theme/scale switching."""

    theme_changed = Signal(object)

    def __init__(self, app: QApplication, name: str = DEFAULT_THEME, font_scale: float = 1.0):
        super().__init__(app)
        self._app = app
        self._palette: Palette = palette_for(name)
        self._font_scale: float = self._clamp_scale(font_scale)
        self._style = _WorkstationStyle(self._palette)
        app.setStyle(self._style)
        self.ui_font, self.mono_font = resolve_font_families(app)
        self._apply()

    @staticmethod
    def _clamp_scale(value: float) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = 1.0
        return max(0.8, min(1.5, v))

    @property
    def palette(self) -> Palette:
        return self._palette

    @property
    def name(self) -> str:
        return self._palette.name

    @property
    def font_scale(self) -> float:
        return self._font_scale

    def switch(self, name: str) -> None:
        self._palette = palette_for(name)
        self._apply()
        self.theme_changed.emit(self._palette)

    def toggle(self) -> str:
        self.switch("light" if self._palette.dark else "dark")
        return self._palette.name

    def set_font_scale(self, scale: float) -> None:
        self._font_scale = self._clamp_scale(scale)
        self._apply()
        self.theme_changed.emit(self._palette)

    def _apply(self) -> None:
        p = self._palette
        self._style.palette = p
        qpal = QPalette()
        qpal.setColor(QPalette.Window, QColor(p.canvas))
        qpal.setColor(QPalette.WindowText, QColor(p.ink))
        qpal.setColor(QPalette.Base, QColor(p.raised))
        qpal.setColor(QPalette.AlternateBase, QColor(p.surface))
        qpal.setColor(QPalette.Text, QColor(p.ink))
        qpal.setColor(QPalette.Button, QColor(p.raised))
        qpal.setColor(QPalette.ButtonText, QColor(p.ink))
        qpal.setColor(QPalette.Highlight, QColor(p.selection_bg))
        qpal.setColor(QPalette.HighlightedText, QColor(p.selection_ink))
        qpal.setColor(QPalette.Mid, QColor(p.border_strong))
        qpal.setColor(QPalette.Dark, QColor(p.border))
        qpal.setColor(QPalette.Light, QColor(p.overlay))
        qpal.setColor(QPalette.PlaceholderText, QColor(p.ink_faint))
        qpal.setColor(QPalette.ToolTipBase, QColor(p.raised))
        qpal.setColor(QPalette.ToolTipText, QColor(p.ink))
        self._app.setPalette(qpal)

        base_font = QFont(self.ui_font, _pt("body", self._font_scale))
        self._app.setFont(base_font)
        qss = build_stylesheet(p, self.ui_font, self.mono_font, self._font_scale)
        self._app.setStyleSheet(qss)
