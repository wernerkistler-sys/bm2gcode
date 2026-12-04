"""Plain assert-based tests for tool.py's short tool names.

Run with: python tests/test_tool.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from constants import TOOL_PROFILES
from tool import PROFILE_CODES, tool_code

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


print("tool_code")
check("every profile has a code", set(PROFILE_CODES) == set(TOOL_PROFILES))
check("codes are distinct", len(set(PROFILE_CODES.values())) == len(PROFILE_CODES))
check("end mill", tool_code("End Mill", "6", "90") == "EM6")
check("ball, trailing zeros dropped", tool_code("Ball", "3.1750", "90") == "BM3.175")
check("float diameter", tool_code("Ball", 0.5) == "BM0.5")
check("v-bit shows its angle", tool_code("V-Bit", "12", "60") == "VB60°")
check("custom", tool_code("Custom", "8") == "SP8")
check("lollipop", tool_code("Lollipop", "6.35") == "LP6.35")
check("t-slot", tool_code("T-Slot", "20") == "TS20")
check("dovetail", tool_code("Dovetail", "12.7") == "DT12.7")
check("unparsable diameter left out", tool_code("End Mill", "") == "EM")
check("missing angle left out", tool_code("V-Bit", "6", None) == "VB")

if FAILURES:
    print(f"\n{len(FAILURES)} failure(s)")
    sys.exit(1)
print("\nall passed")
