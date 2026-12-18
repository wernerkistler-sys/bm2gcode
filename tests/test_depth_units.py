"""Plain assert-based tests for depth_units.py.

Run with: python tests/test_depth_units.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import depth_units as du  # noqa: E402

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


print("parse")
check("plain number keeps unit", du.parse("12", '%') == (12.0, '%'))
check("plain number keeps mm", du.parse("12.5", 'mm') == (12.5, 'mm'))
check("mm suffix switches", du.parse("12mm", '%') == (12.0, 'mm'))
check("% suffix switches", du.parse("40 %", 'mm') == (40.0, '%'))
check("case and spacing", du.parse("  3.5 MM ", '%') == (3.5, 'mm'))
check("leading dot", du.parse(".5mm", '%') == (0.5, 'mm'))
check("exponent", du.parse("1e1", '%') == (10.0, '%'))
check("garbage is None", du.parse("abc", '%') is None)
check("empty is None", du.parse("", '%') is None)
check("unknown suffix is None", du.parse("12 cm", '%') is None)
check("two numbers is None", du.parse("1 2", '%') is None)

print("convert")
check("% to mm", close(du.convert(50, '%', 'mm', 20.0), 10.0))
check("mm to %", close(du.convert(5, 'mm', '%', 20.0), 25.0))
check("same unit", du.convert(7, 'mm', 'mm', 20.0) == 7.0)
check("round trip", close(du.convert(du.convert(33.3, '%', 'mm', 7.0), 'mm', '%', 7.0), 33.3))

print("fraction")
check("% fraction", close(du.fraction(60, '%', 20.0), 0.6))
check("mm fraction", close(du.fraction(12, 'mm', 20.0), 0.6))
check("mm above max clamps", du.fraction(30, 'mm', 20.0) == 1.0)
check("% above 100 clamps", du.fraction(150, '%', 20.0) == 1.0)
check("negative clamps", du.fraction(-1, 'mm', 20.0) == 0.0)

print("fmt")
check("integer", du.fmt(12.0) == "12")
check("thirds rounded", du.fmt(100 / 3) == "33.333")
check("trailing zeros", du.fmt(2.5) == "2.5")
check("zero", du.fmt(0.0) == "0")
check("tiny negative is zero", du.fmt(-0.0001) == "0")

if FAILURES:
    print(f"\n{len(FAILURES)} failure(s)")
    sys.exit(1)
print("\nall ok")
