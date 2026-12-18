"""The app's look: the Sun Valley ttk theme (sv-ttk) in dark or light.

``apply(root, mode)`` sets the theme, the UI font family and the colours of
the app's own label styles (``Muted.TLabel``, ``Warning.TLabel``,
``Error.TLabel``, ``Heading.TLabel``, ``SelectedStepInfo.TLabel``,
``Result.TLabel``, ``Disclosure.TLabel``, ``UnitToggle.TLabel``,
``Group.TLabelframe``) and redraws the ``chevron``
images in the mode's colours. Widgets that are not ttk (tk.Text, tk.Listbox,
tk.Canvas, tk.PanedWindow, menus) take their colours from the palette
sv-ttk sets with ``tk_setPalette``, so they must not set their own
background. Without sv-ttk installed the
built-in ``clam`` theme is used, always light.

The chosen mode is a user-wide preference, kept in ``appearance.json`` next
to the tool library.
"""
from __future__ import annotations

import base64
import json
import os
import struct
import zlib
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

import numpy as np

try:
    import sv_ttk
except ImportError:
    sv_ttk = None

MODES = ('dark', 'light')
DEFAULT_MODE = 'dark'

# Semantic colours of the app's own styles and of the classic widgets'
# details that tk_setPalette does not cover.
PALETTES = {
    'dark': {
        'fg':       '#fafafa',
        'field':    '#2b2b2b',
        'border':   '#3d3d3d',
        'muted':    '#9d9d9d',
        'accent':   '#57c8ff',
        'warning':  '#f0b050',
        'error':    '#ff7070',
        'sash':     '#2c2c2c',
        'disabled': '#595959',
    },
    'light': {
        'fg':       '#1c1c1c',
        'field':    '#ffffff',
        'border':   '#c8c8c8',
        'muted':    '#6b6b6b',
        'accent':   '#005fb8',
        'warning':  '#a06000',
        'error':    '#c02020',
        'sash':     '#d4d4d4',
        'disabled': '#a0a0a0',
    },
}

# UI font families on Windows and macOS in order of preference; the first
# one Tk knows is used. On X11 the desktop's own sans-serif font (what Tk's
# default font resolves to through fontconfig) is kept.
_FAMILIES = ('Segoe UI Variable Text', 'Segoe UI', 'SF Pro Text',
             'Helvetica Neue')
# Body text size in pixels (negative Tk font size).
_BODY_PX = -13

# The app's named fonts, derived from the body font: name -> (size, weight).
_DERIVED = {
    'AppBoldFont':      (_BODY_PX, 'bold', False),
    'AppSmallFont':     (-10, 'normal', False),
    'AppTitleFont':     (-16, 'bold', False),
    'AppDisplayFont':   (-18, 'normal', False),
    'AppUnderlineFont': (_BODY_PX, 'normal', True),
}

_listeners = []
_mode = None
# tkinter deletes a named font when its Font object is collected, so the
# app's named fonts are kept here.
_fonts = {}
_family_cache = []
# (direction, hover) -> PhotoImage, redrawn in place on a theme change.
_chevrons = {}

# sv-ttk's configure_colors (run on <<ThemeChanged>>) calls tk_setPalette,
# which also sets the -foreground and -background of every ttk widget whose
# colour is unset, so styles could no longer colour them. The wrapper
# clears those again on the ttk widgets (classes T + capital letter).
_PALETTE_TCL = """
rename configure_colors sv_configure_colors
proc configure_colors {} {
    sv_configure_colors
    app_clear_ttk_colors .
}
proc app_clear_ttk_colors {w} {
    if {[string match {T[A-Z]*} [winfo class $w]]} {
        catch {$w configure -foreground {}}
        catch {$w configure -background {}}
    }
    foreach child [winfo children $w] {
        app_clear_ttk_colors $child
    }
}
"""

# sv-ttk's metrics are made for sparse forms: a field is 32 px tall for
# 18 px of text, a tab 43 px, and a spinbox's arrows sit side by side, 34 px
# each. These elements and layouts keep its images but tighten the padding,
# so a sidebar row is about 25 px tall: fields get 2 px of vertical padding
# inside their 5 px image border, tabs and buttons less padding. The
# spinbox arrows stack in a 20 px column (Tk's own spinbox arrangement; its
# bindings find the arrows by the element name's "uparrow"/"downarrow"
# suffix) and the combobox arrow is narrower.
# Tk's own file dialogs (tk_getOpenFile, tk_getSaveFile, tk_chooseDirectory
# on X11) list files in a ::tk::IconList, whose canvas is created white
# with black text regardless of palette or option database. The wrapped
# Create method gives each new icon list the colours in ::app_theme. Tk
# keeps a dialog hidden for reuse, so app_forget_file_dialogs destroys the
# cached ones (__tk_filedialog, __tk_choosedir under any parent) when the
# theme changes; the next call builds them anew.
_FILE_DIALOG_TCL = """
auto_load ::tk::IconList
oo::define ::tk::IconList renamemethod Create AppTkCreate
oo::define ::tk::IconList method Create {} {
    my AppTkCreate
    $canvas configure -background $::app_theme(field)
    set fill $::app_theme(fg)
}
proc app_forget_file_dialogs {w} {
    foreach child [winfo children $w] {
        if {[winfo name $child] in {__tk_filedialog __tk_choosedir}} {
            destroy $child
        } else {
            app_forget_file_dialogs $child
        }
    }
}
"""

_COMPACT_TCL = """
ttk::style theme settings sun-valley-%(mode)s {
    upvar #0 ttk::theme::sv_%(mode)s::I app_sv_I
    set field_images [list $app_sv_I(textbox-rest) \\
        {focus hover !invalid} $app_sv_I(textbox-focus) \\
        invalid $app_sv_I(textbox-error) \\
        disabled $app_sv_I(textbox-dis) \\
        focus $app_sv_I(textbox-focus) \\
        hover $app_sv_I(textbox-hover)]
    ttk::style element create Compact.field image $field_images \\
        -border 5 -padding {5 2} -sticky nsew
    ttk::style element create Compact.combofield image [list $app_sv_I(textbox-rest) \\
        {readonly focus} $app_sv_I(button-focus) \\
        {readonly disabled} $app_sv_I(button-dis) \\
        {readonly pressed} $app_sv_I(button-pressed) \\
        {readonly hover} $app_sv_I(button-hover) \\
        readonly $app_sv_I(button-rest) \\
        {focus hover !invalid} $app_sv_I(textbox-focus) \\
        invalid $app_sv_I(textbox-error) \\
        disabled $app_sv_I(textbox-dis) \\
        focus $app_sv_I(textbox-focus) \\
        hover $app_sv_I(textbox-hover)] \\
        -border 5 -padding {5 2} -sticky nsew
    ttk::style element create Compact.uparrow image $app_sv_I(up) \\
        -width 20 -height 10 -sticky {}
    ttk::style element create Compact.downarrow image $app_sv_I(down) \\
        -width 20 -height 10 -sticky {}
    ttk::style element create Compact.arrow image $app_sv_I(down) \\
        -width 24 -sticky {}
    ttk::style element create Compact.tab image [list $app_sv_I(tab-rest) \\
        selected $app_sv_I(tab-selected) \\
        active $app_sv_I(tab-hover)] \\
        -border 13 -padding {12 7 12 5}

    ttk::style layout TEntry {
        Compact.field -sticky nsew -children {
            Entry.padding -sticky nsew -children {
                Entry.textarea -sticky nsew
            }
        }
    }
    ttk::style configure TEntry -padding {2 0 2 1}
    ttk::style layout TSpinbox {
        Compact.field -side top -sticky we -children {
            null -side right -sticky ns -children {
                Compact.uparrow -side top -sticky nse
                Compact.downarrow -side bottom -sticky nse
            }
            Spinbox.padding -sticky nswe -children {
                Spinbox.textarea -sticky nsew
            }
        }
    }
    ttk::style configure TSpinbox -padding {2 0 0 1}
    ttk::style layout TCombobox {
        Compact.combofield -sticky nsew -children {
            Compact.arrow -side right -sticky ns
            Combobox.padding -sticky nsew -children {
                Combobox.textarea -sticky nsew
            }
        }
    }
    ttk::style configure TCombobox -padding {2 0 0 1}
    ttk::style layout TNotebook.Tab {
        Compact.tab -sticky nswe -children {
            Notebook.padding -side top -sticky nswe -children {
                Notebook.focus -side top -sticky nswe -children {
                    Notebook.label -side top -sticky {}
                }
            }
        }
    }
    ttk::style configure TButton -padding {8 0 8 1}
    ttk::style configure Accent.TButton -padding {8 0 8 1}
    ttk::style configure TCheckbutton -padding {4 2}
    ttk::style configure TRadiobutton -padding {4 2}
}
"""


def available():
    """Whether sv-ttk is installed, i.e. whether dark mode is offered."""
    return sv_ttk is not None


def mode():
    """The mode in use: 'dark' or 'light' (None before ``apply``)."""
    return _mode


def colors():
    """The palette of the mode in use."""
    return PALETTES[_mode or 'light']


def font(name):
    """The name of one of the app's named fonts ('bold', 'small', 'title',
    'display', 'underline'), created from the body font on first use."""
    full = f"App{name.capitalize()}Font"
    if full not in tkfont.names():
        size, weight, underline = _DERIVED[full]
        _fonts[full] = tkfont.Font(name=full, family=_family(), size=size,
                                   weight=weight, underline=underline)
    return full


def on_change(callback, widget=None):
    """Call *callback()* after every later theme change; with *widget*,
    only while that widget exists."""
    _listeners.append((callback, widget))


def chevron(direction, hover=False):
    """A chevron image pointing 'right' or 'down', antialiased in the
    palette's muted colour (accent with *hover*), sized to the bold font.
    The same image is redrawn in place after every theme change, so the
    widgets showing it follow the theme."""
    key = (direction, hover)
    if key not in _chevrons:
        _chevrons[key] = tk.PhotoImage(data=_chevron_png(*key), format='png')
    return _chevrons[key]


def disclosure_image(widget, collapsed):
    """Give a Disclosure.TLabel *widget* the chevron of its state, with the
    accent-coloured one while the pointer is over it."""
    d = 'right' if collapsed else 'down'
    widget.configure(image=(chevron(d), 'active', chevron(d, hover=True)),
                     compound=tk.LEFT)


def bind_hover(widget, *targets):
    """Put *widget* in the ttk 'active' state while the pointer is over it
    or any of *targets*."""
    def enter(_e):
        widget.state(['active'])

    def leave(_e):
        widget.state(['!active'])
    for w in (widget, *targets):
        w.bind('<Enter>', enter, add='+')
        w.bind('<Leave>', leave, add='+')


def _chevron_png(direction, hover):
    c = colors()
    colour = c['accent' if hover else 'muted']
    rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    try:
        line = tkfont.nametofont(font('bold')).metrics('linespace')
    except (tk.TclError, RuntimeError):
        line = 17
    n = max(9, round(line * 0.7))
    # Supersampled distance to the chevron's two strokes, in unit box
    # coordinates (y down), averaged into the coverage of each pixel.
    ss = 4
    t = (np.arange(n * ss) + 0.5) / (n * ss)
    y, x = np.meshgrid(t, t, indexing='ij')
    if direction == 'right':
        x, y = y, x
    pts = ((0.22, 0.36), (0.5, 0.64), (0.78, 0.36))
    dist = np.full(x.shape, np.inf)
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        u = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy),
                    0.0, 1.0)
        dist = np.minimum(dist, np.hypot(x - ax - u * dx, y - ay - u * dy))
    half = 0.8 / n   # stroke of 1.6 px
    cover = np.clip((half - dist) * n * ss + 0.5, 0.0, 1.0)
    alpha = cover.reshape(n, ss, n, ss).mean(axis=(1, 3))
    rgba = np.zeros((n, n, 4), np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.round(alpha * 255).astype(np.uint8)
    return base64.b64encode(_png(rgba)).decode('ascii')


def _png(rgba):
    h, w = rgba.shape[:2]
    raw = b''.join(b'\x00' + rgba[r].tobytes() for r in range(h))

    def chunk(tag, data):
        body = tag + data
        return (struct.pack('>I', len(data)) + body
                + struct.pack('>I', zlib.crc32(body) & 0xffffffff))
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw))
            + chunk(b'IEND', b''))


def style_field(widget):
    """Give a tk.Text or tk.Listbox the look of a ttk entry field (the
    theme's field colours and a one-pixel border that highlights on focus),
    now and after every theme change."""
    def update():
        c = colors()
        widget.configure(background=c['field'], foreground=c['fg'],
                         relief=tk.FLAT, borderwidth=0,
                         highlightthickness=1,
                         highlightbackground=c['border'],
                         highlightcolor=c['accent'],
                         selectbackground=c['accent'],
                         selectforeground=c['field'])
        if isinstance(widget, tk.Text):
            widget.configure(insertbackground=c['fg'], padx=4, pady=2)
    update()
    on_change(update, widget)


def apply(root, new_mode):
    """Use *new_mode* ('dark' or 'light'); returns the mode in effect, which
    is 'light' when sv-ttk is missing."""
    global _mode
    if new_mode not in MODES:
        new_mode = DEFAULT_MODE
    if sv_ttk is not None:
        if not getattr(root, '_app_compact_layouts', False):
            sv_ttk.get_theme(root)   # loads both Sun Valley themes
            for m in MODES:
                root.tk.eval(_COMPACT_TCL % {'mode': m})
            root.tk.eval(_PALETTE_TCL)
            root._app_compact_layouts = True
        sv_ttk.set_theme(new_mode, root)
    else:
        ttk.Style(root).theme_use('clam')
        new_mode = 'light'
    _mode = new_mode
    # sv-ttk's tk_setPalette writes *foreground/*background into the option
    # database, which ttk widgets read into their own -foreground and
    # -background, overriding their style's colours. Empty values (at a
    # higher priority) leave those to the style.
    for cls in ('TLabel', 'TButton', 'TCheckbutton', 'TRadiobutton',
                'TMenubutton'):
        for option in ('foreground', 'background'):
            root.option_add(f'*{cls}.{option}', '', 'interactive')
    _configure_fonts(root)
    _configure_styles(root)
    _configure_file_dialogs(root)
    for key, image in _chevrons.items():
        image.configure(data=_chevron_png(*key))
    for entry in list(_listeners):
        callback, widget = entry
        if widget is not None and not _exists(widget):
            _listeners.remove(entry)
            continue
        callback()
    return _mode


def _configure_file_dialogs(root):
    if not getattr(root, '_app_file_dialog_hook', False):
        root.tk.eval(_FILE_DIALOG_TCL)
        root._app_file_dialog_hook = True
    c = colors()
    root.tk.call('array', 'set', '::app_theme',
                 ('field', c['field'], 'fg', c['fg']))
    root.tk.call('app_forget_file_dialogs', '.')


def _exists(widget):
    try:
        return bool(widget.winfo_exists())
    except tk.TclError:
        return False


def _family():
    """The UI font family, chosen once, before TkDefaultFont is changed."""
    if not _family_cache:
        default = tkfont.nametofont('TkDefaultFont')
        family = default.actual('family')
        if default._tk.call('tk', 'windowingsystem') != 'x11':
            families = set(tkfont.families())
            family = next((f for f in _FAMILIES if f in families), family)
        _family_cache.append(family)
    return _family_cache[0]


def _configure_fonts(root):
    family = _family()
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont',
                 'TkHeadingFont', 'TkCaptionFont'):
        tkfont.nametofont(name).configure(family=family, size=_BODY_PX)
    # sv-ttk's own fonts name "Segoe UI Variable", which only Windows has.
    for name in tkfont.names(root):
        if name.startswith('SunValley'):
            tkfont.nametofont(name).configure(family=family)
    if sv_ttk is not None:
        tkfont.nametofont('SunValleyBodyFont').configure(size=_BODY_PX)
        tkfont.nametofont('SunValleyBodyStrongFont').configure(
            size=_BODY_PX, weight='bold')
        tkfont.nametofont('SunValleyCaptionFont').configure(size=-11)
    for full, (size, weight, underline) in _DERIVED.items():
        if full in tkfont.names(root):
            tkfont.nametofont(full).configure(family=family, size=size,
                                              weight=weight, underline=underline)
        else:
            _fonts[full] = tkfont.Font(root, name=full, family=family, size=size,
                                       weight=weight, underline=underline)


def _configure_styles(root):
    c = colors()
    style = ttk.Style(root)
    style.configure('Muted.TLabel', foreground=c['muted'])
    style.configure('Warning.TLabel', foreground=c['warning'])
    style.configure('Error.TLabel', foreground=c['error'])
    style.configure('Heading.TLabel', font='AppTitleFont')
    style.configure('Placeholder.TLabel', font='AppDisplayFont',
                    foreground=c['muted'])
    style.configure('SelectedStepInfo.TLabel', font='AppBoldFont',
                    foreground=c['accent'])
    # An untitled group box: no margins around its (one-pixel) label
    # widget, so no empty title row sits above its content.
    style.configure('Group.TLabelframe', labelmargins=0)
    style.configure('Disclosure.TLabel', font='AppBoldFont',
                    foreground=c['fg'])
    # Only the colours change on hover: clam would also lighten the
    # background of an active label.
    style.map('Disclosure.TLabel', foreground=[('active', c['accent'])],
              background=[('active', style.lookup('TLabel', 'background'))])
    # A clickable unit tag (widgets.DepthEntry): muted like the plain unit
    # tags, underlined, in the accent colour on hover.
    style.configure('UnitToggle.TLabel', font='AppUnderlineFont',
                    foreground=c['muted'])
    style.map('UnitToggle.TLabel', foreground=[('active', c['accent'])],
              background=[('active', style.lookup('TLabel', 'background'))])
    style.configure('Result.TLabel', font='AppBoldFont',
                    foreground=c['accent'])
    if sv_ttk is None:
        _configure_clam_accent(style)


# clam's Accent.TButton (sv-ttk has its own): a solid accent-blue button
# with white text. clam draws a button's bevel from lightcolor/darkcolor,
# set here to the fill colour so the button is flat.
_CLAM_ACCENT = {
    'normal':   '#005fb8',
    'active':   '#1a6fc4',
    'pressed':  '#004c94',
    'disabled': '#b5cbe2',
}


def _configure_clam_accent(style):
    a = _CLAM_ACCENT
    style.configure('Accent.TButton', background=a['normal'],
                    foreground='#ffffff', bordercolor=a['pressed'],
                    lightcolor=a['normal'], darkcolor=a['normal'],
                    focuscolor='#ffffff')
    states = [('disabled', a['disabled']), ('pressed', a['pressed']),
              ('active', a['active'])]
    style.map('Accent.TButton',
              background=states, lightcolor=states, darkcolor=states,
              foreground=[('disabled', '#f0f0f0')])


# ── Preference file ─────────────────────────────────────────────────────

def default_path():
    from tool_library import ToolLibrary
    return os.path.join(os.path.dirname(ToolLibrary.default_path()),
                        'appearance.json')


def load_mode(path):
    """The saved mode, or ``DEFAULT_MODE`` when there is none or the file
    cannot be read."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            value = json.load(f).get('theme')
    except (OSError, ValueError, AttributeError):
        return DEFAULT_MODE
    return value if value in MODES else DEFAULT_MODE


def save_mode(path, value):
    """Write *value* atomically; returns False when it could not be saved."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'theme': value}, f, indent=2)
        os.replace(tmp, path)
    except OSError:
        return False
    return True
