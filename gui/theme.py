from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

# ===================================================================================================== tokens
ACCENT = "#2a78d6"            # primary (Let's go, links, selection)
ACCENT_DARK = "#1d5fae"
SUCCESS = "#1f9d55"
WARNING = "#e07b00"
DANGER = "#d03b3b"
BG = "#f4f6f9"                # window background
SURFACE = "#ffffff"           # cards, tables, panels
SURFACE_ALT = "#f8fafc"       # alternating rows
BORDER = "#d6dbe3"
TEXT = "#1f2933"
MUTED = "#5f6b7a"
DISABLED_TEXT = "#9aa5b1"
SELECTION_BG = "#d7e7fb"

FONT_FAMILIES = ["Noto Sans", "Noto Sans CJK KR", "Ubuntu", "DejaVu Sans", "Liberation Sans", "Sans Serif"]
MONO_FAMILIES = ["Noto Sans Mono", "DejaVu Sans Mono", "Liberation Mono", "Monospace"]
FONT_PT = 9.0
# Spin boxes / combo boxes are NOT in the stylesheet on purpose: any QSS on them switches Qt to styled drawing and the
# Fusion up/down arrows break. They follow the palette instead.


@dataclass(frozen=True)
class MissionState:
    key: str
    label: str
    color: str            # chip / timeline segment
    text: str = "#ffffff"


# Mission states shown by the status chip and the phase timeline (gui/mission_bar.py).
STATES: Dict[str, MissionState] = {
    "tracking": MissionState("tracking", "TRACKING", "#7b8794"),
    "flying": MissionState("flying", "FLYING", ACCENT),
    "arrived": MissionState("arrived", "ARRIVED", SUCCESS),
    "hover": MissionState("hover", "HOVER", WARNING),
}


# ===================================================================================================== fonts
def _first_installed(families: List[str]) -> Optional[str]:
    from PySide6.QtGui import QFontDatabase
    have = set(QFontDatabase.families())
    return next((f for f in families if f in have), None)


def ui_font_family() -> str:
    return _first_installed(FONT_FAMILIES) or "Sans Serif"


def mono_font_family() -> str:
    return _first_installed(MONO_FAMILIES) or "Monospace"


# ===================================================================================================== stylesheet
def stylesheet() -> str:
    mono = mono_font_family()
    return f"""
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ color: {TEXT}; }}
QToolTip {{ background: {TEXT}; color: #ffffff; border: none; padding: 4px 6px; }}

QMenuBar {{ background: {SURFACE}; border-bottom: 1px solid {BORDER}; }}
QMenuBar::item:selected {{ background: {SELECTION_BG}; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER}; }}
QMenu::item:selected {{ background: {SELECTION_BG}; color: {TEXT}; }}

QToolBar {{ background: {SURFACE}; border: none; border-bottom: 1px solid {BORDER}; spacing: 4px; padding: 2px 4px; }}
QToolBar QToolButton {{ border: 1px solid transparent; border-radius: 4px; padding: 3px 6px; }}
QToolBar QToolButton:hover {{ background: {SELECTION_BG}; border-color: {BORDER}; }}
QToolBar QToolButton:disabled {{ color: {DISABLED_TEXT}; }}

QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {SURFACE}; padding: 4px 8px; border-bottom: 1px solid {BORDER}; font-weight: 600; }}

QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 4px; background: {SURFACE}; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 4px 9px; border: 1px solid transparent;
               border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: {SURFACE}; color: {ACCENT}; border-color: {BORDER}; border-bottom-color: {SURFACE};
                        font-weight: 600; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; background: {SELECTION_BG}; }}

QGroupBox {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; margin-top: 14px; padding: 8px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; font-weight: 600; }}

QPushButton {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 5px; padding: 4px 10px; }}
QPushButton:hover {{ border-color: {ACCENT}; background: #f0f6fe; }}
QPushButton:pressed {{ background: {SELECTION_BG}; }}
QPushButton:disabled {{ color: {DISABLED_TEXT}; background: {SURFACE_ALT}; }}

QLineEdit {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 4px; padding: 2px 4px;
    selection-background-color: {SELECTION_BG}; selection-color: {TEXT}; }}
QLineEdit:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; selection-background-color: {SELECTION_BG}; selection-color: {TEXT}; }}

QTableView {{ background: {SURFACE}; alternate-background-color: {SURFACE_ALT}; gridline-color: #e6e9ee;
             border: none; selection-background-color: {SELECTION_BG}; selection-color: {TEXT}; }}
QTableView, QHeaderView {{ font-family: "{mono}"; }}
QHeaderView::section {{ background: {SURFACE_ALT}; color: {MUTED}; border: none; border-right: 1px solid #e6e9ee;
                        border-bottom: 1px solid {BORDER}; padding: 3px 4px; font-weight: 600; }}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {SURFACE}; border: 2px solid {ACCENT}; width: 12px; height: 12px; margin: -6px 0;
                              border-radius: 8px; }}

QStatusBar {{ background: {SURFACE}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:hover {{ background: {SELECTION_BG}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #c3cad4; border-radius: 4px; min-height: 24px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #c3cad4; border-radius: 4px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
"""


def button_style(bg: str, disabled_bg: str, size_px: int = 14) -> str:
    """Filled call-to-action button (Let's go / Resume)."""
    return (f"QPushButton{{font-weight:700; font-size:{size_px}px; color:white; background:{bg}; border:none; border-radius:6px}}"
            f"QPushButton:hover{{background:{bg}; border:2px solid rgba(0,0,0,0.15)}}"
            f"QPushButton:disabled{{background:{disabled_bg}; color:#ffffff}}")


# ===================================================================================================== apply
def apply(app) -> None:
    """Theme the QApplication once (idempotent): Fusion style, palette, font, stylesheet, matplotlib rc."""
    if app is None or app.property("drone_chase_theme"):
        return
    from PySide6.QtGui import QColor, QFont, QPalette
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in ((QPalette.Window, BG), (QPalette.Base, SURFACE), (QPalette.AlternateBase, SURFACE_ALT),
                      (QPalette.Text, TEXT), (QPalette.WindowText, TEXT), (QPalette.Button, SURFACE),
                      (QPalette.ButtonText, TEXT), (QPalette.Highlight, SELECTION_BG), (QPalette.HighlightedText, TEXT),
                      (QPalette.ToolTipBase, TEXT), (QPalette.ToolTipText, "#ffffff"), (QPalette.Link, ACCENT)):
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(DISABLED_TEXT))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(DISABLED_TEXT))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(DISABLED_TEXT))
    app.setPalette(pal)
    f = QFont(ui_font_family())
    f.setPointSizeF(FONT_PT)
    app.setFont(f)
    app.setStyleSheet(stylesheet())
    apply_matplotlib()
    app.setProperty("drone_chase_theme", True)


def apply_matplotlib() -> None:
    """Same fonts / greys in the plots as in the widgets."""
    import matplotlib as mpl
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in FONT_FAMILIES if f in names] + ["DejaVu Sans"]
    mono = [f for f in MONO_FAMILIES if f in names] + ["DejaVu Sans Mono"]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fam, "font.monospace": mono, "font.size": 9,
        "axes.edgecolor": "#9aa5b1", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "grid.color": "#c3cad4",
        "legend.edgecolor": BORDER, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
