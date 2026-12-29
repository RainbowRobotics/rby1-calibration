"""Builds the application stylesheet from ui/theme.yaml tokens and the ui/dark_theme.qss template."""
import math
import re

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QScrollArea, QStackedWidget, QWidget

from core.storage import CONFIG_PATHS, ConfigStorage, FileStorage

TOKEN = re.compile(r"\{\{\s*([a-z_]+(?:\.[a-z_]+)+)\s*\}\}")
HEX = re.compile(r"#[0-9a-fA-F]{6}")


def _flatten(data, prefix=""):
    tokens = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            tokens.update(_flatten(value, name + "."))
        else:
            tokens[name] = str(value)
    return tokens


def load_tokens(path=None):
    """{"surface.base": "<#rrggbb>", ...}. A value that is not #rrggbb is refused here, not at paint time."""
    path = path or CONFIG_PATHS["theme_yaml"]
    tokens = _flatten(ConfigStorage.load(path) or {})
    bad = {name: value for name, value in tokens.items() if not HEX.fullmatch(value)}
    if bad:
        raise ValueError(f"{path}: colour tokens must be #rrggbb: {bad}")
    return tokens


def build_stylesheet(tokens, template_path=None):
    """Fills every {{token}} in the QSS template; an unknown token stops the app instead of a blank colour."""
    template_path = template_path or CONFIG_PATHS["dark_theme_qss"]
    with FileStorage.open(template_path, "r", encoding="utf-8") as stream:
        template = stream.read()
    missing = sorted({name for name in TOKEN.findall(template) if name not in tokens})
    if missing:
        raise ValueError(f"{template_path} uses tokens missing from the theme: {missing}")
    return TOKEN.sub(lambda m: tokens[m.group(1)], template)


TOKENS = load_tokens()
DARK_STYLESHEET = build_stylesheet(TOKENS)


def color(name):
    """Token value for places a role property cannot reach: rich text, QColor, sub-control rules."""
    return TOKENS[name]


def bgr(hex_color):
    """'#rrggbb' token value as an OpenCV (b, g, r) tuple, for drawing on camera frames."""
    value = hex_color.lstrip("#")
    return int(value[4:6], 16), int(value[2:4], 16), int(value[0:2], 16)


def set_role(widget, **roles):
    """setProperty + repolish; without the repolish Qt keeps the colour of the previous role.
    A label has one text colour role: setting status clears tone and the other way round."""
    if "status" in roles:
        roles.setdefault("tone", "")
    elif "tone" in roles:
        roles.setdefault("status", "")
    for role, value in roles.items():
        widget.setProperty(role, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def wrapped_text_height(label, width):
    """Height a word-wrapped label's text needs at `width`. QLabel.heightForWidth also counts the label's current
    minimum height, so a minimum reserved while the window was narrower never came back down (2026-12-03)."""
    text = label.text()
    if label.textFormat() == Qt.RichText or ("<" in text and ">" in text):
        return label.heightForWidth(width)        # rich text: Qt's own measure (minimum included)
    m, margin = label.contentsMargins(), label.margin()
    inner = max(1, width - m.left() - m.right() - 2 * margin)
    rect = label.fontMetrics().boundingRect(QRect(0, 0, inner, 1 << 20), int(label.alignment()) | Qt.TextWordWrap,
                                            label.text())
    return rect.height() + m.top() + m.bottom() + 2 * margin


TAB_FOCUS = (Qt.TabFocusReason, Qt.BacktabFocusReason)
TAB_KEYS = (Qt.Key_Tab, Qt.Key_Backtab)


class FocusRing(QObject):
    """Marks the widget that got focus from the keyboard (focus_visible="true"); the theme draws a ring on it.
    A mouse click also moves focus, but a ring left on the last clicked button would only be noise.

    Qt also reports TabFocusReason when the focused widget is disabled or hidden and focus moves on by itself,
    which drew rings on random buttons whenever a run locked them (user, 2026-12-11). So a Tab focus counts
    only right after a real Tab / Shift+Tab key press."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tab_pressed = False

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.KeyPress:
            self.tab_pressed = event.key() in TAB_KEYS
        elif kind == QEvent.MouseButtonPress:
            self.tab_pressed = False
        elif kind in (QEvent.FocusIn, QEvent.FocusOut) and isinstance(obj, QWidget):
            visible = ""
            if kind == QEvent.FocusIn:
                reason = event.reason()
                visible = "true" if reason == Qt.ShortcutFocusReason or (reason in TAB_FOCUS and self.tab_pressed) else ""
                self.tab_pressed = False
            if (obj.property("focus_visible") or "") != visible:
                set_role(obj, focus_visible=visible)
        return False


def install_focus_ring(app):
    ring = FocusRing(app)
    app.installEventFilter(ring)
    return ring


PX = re.compile(r"(?<![\w.#-])(\d+(?:\.\d+)?)px")
QT_MAX = 16777215


def scale_css(css, factor):
    """Every px length times factor; a non-zero length stays at least 1 px so thin borders do not vanish."""
    if factor == 1.0:
        return css

    def sub(match):
        value = float(match.group(1))
        if not value:
            return "0px"
        declaration = css[max(css.rfind(";", 0, match.start()), css.rfind("{", 0, match.start())) + 1:match.start()]
        # Radii round down: a 20 px dot is 15 px at 0.755, and a radius rounded up to 8 px (over half the size)
        # makes Qt drop the rounding and draw a square.
        scaled = math.floor(value * factor) if "radius" in declaration else round(value * factor)
        return f"{max(1, scaled)}px"
    return PX.sub(sub, css)


def _scaled(size, factor):
    return QSize(*(v if v >= QT_MAX else max(1, round(v * factor)) if v else 0 for v in (size.width(), size.height())))


def _layouts(layout):
    yield layout
    for index in range(layout.count()):
        child = layout.itemAt(index).layout()
        if child is not None:
            yield from _layouts(child)


class UiScaler(QObject):
    """One size factor for the whole UI, chosen so no scrolled page needs to scroll (2026-12-02).

    What is scaled, each from the base it had as written: every widget's own style sheet (px lengths; a sheet
    the code sets later arrives as StyleChange), explicit minimum/maximum sizes and layout margins/spacing
    (taken when the widget is first polished), and images a label already showed when first polished.
    Not scaled: fonts set with setFont (the theme's font-size wins anyway), sizes the code changes after the
    first polish, an image swapped while the factor is below 1 (until the next fit), drawn widgets' own sizes.

    fit(): the scrolled pages are the QScrollAreas inside QStackedWidgets (wizard slides, Camera/Advanced
    tabs). Each visible stack is measured from layout hints at its current size, hidden pages included, and
    the factor is lowered until all fit or reaches MIN_FACTOR; below that the pages scroll as before. A stack
    that is hidden is measured when it is shown; what each stack needed is kept until the window size changes,
    so switching tabs does not make the UI grow and shrink."""

    MIN_FACTOR = 0.75
    FIT_DELAY_MS = 200

    def __init__(self, window, factor=1.0):
        super().__init__(window)
        self.window = window
        self.factor = factor
        self.fitting = False
        self.fit_size = None
        self.needed = {}
        self.fit_timer = QTimer(self)
        self.fit_timer.setSingleShot(True)
        self.fit_timer.timeout.connect(self.fit)

    def schedule_fit(self, remeasure=False):
        """remeasure: forget what the stacks needed (texts changed, e.g. a language switch)."""
        if remeasure:
            self.needed = {}
        if not self.fitting:
            self.fit_timer.start(self.FIT_DELAY_MS)

    def eventFilter(self, obj, event):
        kind = event.type()
        if isinstance(obj, QWidget):
            if kind == QEvent.Polish:
                self.apply_sizes(obj)
                self.apply_layouts(obj)
                self.apply_image(obj)
                self.apply_css(obj)
            elif kind == QEvent.StyleChange:
                self.apply_css(obj)
            elif (kind == QEvent.Resize and obj is self.window) or (kind == QEvent.Show and isinstance(obj, QScrollArea)):
                self.schedule_fit()
        return False

    def apply_css(self, widget):
        css = widget.styleSheet()
        if not css or css == widget.property("ui_scaled_css"):
            return
        # A sheet that is not the one we wrote is new from the code: it becomes the base.
        scaled = scale_css(css, self.factor)
        widget.setProperty("ui_base_css", css)
        widget.setProperty("ui_scaled_css", scaled)
        if scaled != css:
            widget.setStyleSheet(scaled)

    def apply_sizes(self, widget, force=False):
        # wizard WrappedLabelHeight sets these labels' minimum height from their wrapped text at the current
        # width; a recorded "base" would be a stale height (seen: images pushed 44 px down after a resize).
        if widget.property("wrap_base_min_height") is not None:
            return
        base_min, base_max = widget.property("ui_base_min"), widget.property("ui_base_max")
        current = (widget.minimumSize(), widget.maximumSize())
        last_set = (widget.property("ui_set_min"), widget.property("ui_set_max"))
        # No base yet, or the sizes are not the ones we last set: the code set them (in factor-1 units).
        if base_min is None or (last_set[0] is not None and current != last_set):
            base_min, base_max = current
            widget.setProperty("ui_base_min", base_min)
            widget.setProperty("ui_base_max", base_max)
        if self.factor == 1.0 and not force:
            return
        if base_min.isNull() and base_max.width() >= QT_MAX and base_max.height() >= QT_MAX:
            return
        widget.setMinimumSize(_scaled(base_min, self.factor))
        widget.setMaximumSize(_scaled(base_max, self.factor))
        widget.setProperty("ui_set_min", widget.minimumSize())
        widget.setProperty("ui_set_max", widget.maximumSize())

    def apply_layouts(self, widget, force=False):
        # QWidget.layout(widget): some widgets keep their layout in an attribute named `layout`.
        top = QWidget.layout(widget)
        if top is None:
            return
        for layout in _layouts(top):
            base = layout.property("ui_base_box")
            if base is None:
                m = layout.contentsMargins()
                spacing = ([layout.horizontalSpacing(), layout.verticalSpacing()] if hasattr(layout, "horizontalSpacing")
                           else [layout.spacing()])
                base = [m.left(), m.top(), m.right(), m.bottom()] + spacing
                layout.setProperty("ui_base_box", base)
            if self.factor == 1.0 and not force:
                continue
            scaled = [v if v < 0 else round(v * self.factor) for v in base]
            layout.setContentsMargins(*scaled[:4])
            if len(scaled) == 6:
                layout.setHorizontalSpacing(scaled[4])
                layout.setVerticalSpacing(scaled[5])
            else:
                layout.setSpacing(scaled[4])

    def apply_image(self, widget, force=False):
        """Only labels that already showed an image when first polished: video and plot labels get theirs later
        and fit them to the label themselves."""
        if not isinstance(widget, QLabel):
            return
        pixmap = widget.pixmap()
        if widget.property("ui_base_pixmap") is None:
            if pixmap.isNull() or widget.property("ui_image_checked"):
                widget.setProperty("ui_image_checked", True)
                return
            widget.setProperty("ui_base_pixmap", pixmap)
            widget.setProperty("ui_scaled_key", pixmap.cacheKey())
        elif not pixmap.isNull() and pixmap.cacheKey() != widget.property("ui_scaled_key"):
            widget.setProperty("ui_base_pixmap", pixmap)          # the code swapped the image (sized for factor 1)
        if self.factor == 1.0 and not force:
            return
        base = widget.property("ui_base_pixmap")
        image = base if self.factor == 1.0 else base.scaled(
            max(1, round(base.width() * self.factor)), max(1, round(base.height() * self.factor)),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        widget.setPixmap(image)
        widget.setProperty("ui_scaled_key", image.cacheKey())

    def stack_ratio(self, stack):
        """Largest needed-to-available size over the scroll-area pages of one stack, at the current factor."""
        room = stack.size()
        worst = 0.0
        # The visible page's real scroll range wins over the estimate (nested tabs were a few px short).
        current = stack.currentWidget()
        if isinstance(current, QScrollArea) and current.viewport().height() > 0:
            bar = current.verticalScrollBar()
            worst = (bar.maximum() + current.viewport().height()) / current.viewport().height() if bar.maximum() else 0.0
        for index in range(stack.count()):
            area = stack.widget(index)
            content = area.widget() if isinstance(area, QScrollArea) else None
            if content is None or room.height() <= 0 or room.width() <= 0:
                continue
            # Measured with room for a vertical scroll bar, so a page that only just fits is not taken as fitting.
            width = room.width() - area.verticalScrollBar().sizeHint().width()
            hint = content.minimumSizeHint()
            height = max(hint.height(), content.heightForWidth(width) if content.hasHeightForWidth() else 0)
            worst = max(worst, height / room.height(), hint.width() / room.width())
        return worst

    def fit(self):
        if self.fitting:
            return
        self.fitting = True
        try:
            if self.window.size() != self.fit_size:
                self.fit_size, self.needed = self.window.size(), {}
            stacks = {area.parentWidget() for area in self.window.findChildren(QScrollArea)
                      if isinstance(area.parentWidget(), QStackedWidget)}
            stacks = [stack for stack in stacks if stack.isVisible()]
            if not stacks:
                return
            # What any stack needed at this window size caps the factor: a later pass that can only estimate
            # (its scroll page not shown) must not undo a smaller factor that a real scroll range asked for.
            ceiling = min(self.needed.values(), default=1.0)
            for _ in range(6):
                QApplication.processEvents()          # let the layouts take the last factor before measuring
                ratio = max(self.stack_ratio(stack) for stack in stacks)
                # 1 % margin: the hint estimate and the real layout differ by a pixel or two after rounding.
                want = 1.0 if ratio <= 0 else min(ceiling, 1.0, self.factor / (ratio * 1.01))
                want = max(self.MIN_FACTOR, round(want, 3))
                # A page that really overflows takes even a tiny step down: the floor clamp turned 0.735 into
                # 0.75 at 0.752, and the 0.005 dead band kept a 7 px scroll at 1280x720 (2026-12-04).
                if want == self.factor or (abs(want - self.factor) < 0.005 and ratio <= 1.0):
                    break
                self.set_factor(want)
            for stack in stacks:
                self.needed[id(stack)] = min(self.needed.get(id(stack), 1.0), self.factor)
        finally:
            self.fitting = False

    def live_widgets(self):
        """This window and the visible top-level windows with their children. QApplication.allWidgets()
        also lists widgets that are being destroyed, and touching those crashed (seen in the test suite)."""
        tops = [self.window] + [w for w in QApplication.topLevelWidgets() if w is not self.window and w.isVisible()]
        for top in tops:
            yield top
            yield from top.findChildren(QWidget)

    def set_factor(self, factor):
        if factor == self.factor:
            return
        self.factor = factor
        for widget in self.live_widgets():
            base = widget.property("ui_base_css") or widget.styleSheet()
            if base:
                scaled = scale_css(base, factor)
                widget.setProperty("ui_base_css", base)
                widget.setProperty("ui_scaled_css", scaled)    # so the StyleChange below is not taken as new
                if widget.styleSheet() != scaled:
                    widget.setStyleSheet(scaled)
            # Most widgets were polished while the window was built, before the scaler existed, so their base
            # is taken here on the first change (still the sizes as written, since the factor was 1 until now).
            self.apply_sizes(widget, force=True)
            self.apply_layouts(widget, force=True)
            self.apply_image(widget, force=True)
        # wizard WrappedLabelHeight re-measures its labels on a resize or a parent re-layout; a font change
        # with the same width is neither, so re-measure them here with the new font.
        for widget in self.live_widgets():
            base = widget.property("wrap_base_min_height")
            if base is not None:
                need = max(base, wrapped_text_height(widget, widget.width()))
                if widget.minimumHeight() != need:
                    widget.setMinimumHeight(need)


def install_ui_scaler(window, factor=1.0):
    """Scale the whole application (every window and dialog) by one factor; 1.0 leaves the UI as written."""
    scaler = UiScaler(window, factor)
    QApplication.instance().installEventFilter(scaler)
    return scaler
