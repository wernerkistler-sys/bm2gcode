"""Depth values given either in % of Max cut depth or in mm (no Tk code).

A depth field keeps the unit it was entered in: a value in mm stays the
same number of mm when Max cut depth changes, and the normalised depth it
stands for follows. ``fraction`` turns either into the normalised depth
(0 = stock surface, 1 = Max cut depth) the algorithms and compositing use.
"""
import re

UNITS = ('%', 'mm')

_NUMBER_UNIT = re.compile(
    r'^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(mm|%)?\s*$',
    re.IGNORECASE)


def parse(text, unit):
    """Return (value, unit) for *text*, a number with an optional ``mm`` or
    ``%`` suffix (case and spacing ignored); a suffix overrides *unit*.
    None if *text* isn't such a number."""
    m = _NUMBER_UNIT.match(str(text))
    if m is None:
        return None
    value = float(m.group(1))
    suffix = m.group(2)
    return value, (suffix.lower() if suffix else unit)


def convert(value, from_unit, to_unit, max_depth_mm):
    """*value* in *from_unit* expressed in *to_unit*, with % meaning
    percent of *max_depth_mm*."""
    if from_unit == to_unit:
        return float(value)
    if to_unit == 'mm':
        return float(value) * float(max_depth_mm) / 100.0
    return float(value) / max(float(max_depth_mm), 1e-9) * 100.0


def fraction(value, unit, max_depth_mm):
    """Normalised depth of *value* in *unit*, clamped to [0, 1]: an mm
    value deeper than Max cut depth means full depth."""
    if unit == 'mm':
        f = float(value) / max(float(max_depth_mm), 1e-9)
    else:
        f = float(value) / 100.0
    return min(max(f, 0.0), 1.0)


def fmt(value):
    """*value* rounded to 3 decimals, without trailing zeros."""
    s = f"{round(float(value), 3):.3f}".rstrip('0').rstrip('.')
    return '0' if s in ('', '-0') else s
