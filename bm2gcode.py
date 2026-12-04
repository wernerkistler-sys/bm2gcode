import locale
import os
import tkinter as tk
from app import GCodeGeneratorApp

ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")


def set_window_icon(root):
    """Give the main window (and every Toplevel) the app icon in several
    sizes, so the window manager can pick the best fit."""
    images = []
    for size in (256, 128, 64, 48, 32, 16):
        path = os.path.join(ICON_DIR, f"bm2gcode_{size}.png")
        if os.path.exists(path):
            images.append(tk.PhotoImage(file=path))
    if images:
        root.iconphoto(True, *images)
        root._icon_images = images  # keep references alive


if __name__ == "__main__":
    root = tk.Tk(className="bm2gcode")
    set_window_icon(root)
    app  = GCodeGeneratorApp(root)
    # matplotlib's first figure/canvas setup switches the process' numeric
    # locale to the OS locale (e.g. de_DE, which uses ',' as the decimal
    # separator). Tk's spinbox widgets format values through the C library
    # under that locale, so a comma would leak into fields that float()
    # elsewhere in the app can't parse. Force '.' as the decimal point.
    locale.setlocale(locale.LC_NUMERIC, "C")
    root.mainloop()
