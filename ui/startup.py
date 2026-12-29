"""What the user sees while the app starts: the loading picture, and a window if it cannot start."""
import sys
import traceback


def _close_loading_picture():
    # Exists only in an executable built with the Splash of camera_calibrator.spec.
    try:
        import pyi_splash
    except ImportError:
        return
    if pyi_splash.is_alive():
        pyi_splash.close()


def _has_old_file_error(error):
    while error is not None:
        if type(error).__name__ == "OldVersionError":
            return True
        error = error.__cause__ or error.__context__
    return False


def _show_startup_error(kind, error, trace):
    sys.__excepthook__(kind, error, trace)
    _close_loading_picture()
    if issubclass(kind, KeyboardInterrupt):
        return
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication(sys.argv)
    # 2026-12-27 (user): English only, as no language is chosen yet at this point.
    text = "The app could not start."
    if _has_old_file_error(error):
        text += ("\n\nA settings file is too old. Rename the file shown below and start again; "
                 "a new one is created.")
    box = QMessageBox(QMessageBox.Critical, "Startup Error", text)
    box.setInformativeText(str(error) or kind.__name__)
    box.setDetailedText("".join(traceback.format_exception(kind, error, trace)))
    box.exec()
    app.quit()


def watch_startup():
    """Until startup_finished(), an uncaught error (imports included) opens a window, not only a traceback."""
    sys.excepthook = _show_startup_error


def startup_finished():
    _close_loading_picture()
    if sys.excepthook is _show_startup_error:
        sys.excepthook = sys.__excepthook__
