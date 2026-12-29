"""Time and peak traced memory of the cutting load simulation on a Level
Clearing step (6 mm End Mill, 50 % stepover, 2 mm levels, 10 mm deep).
usage: bench_cutting_load.py W_mm H_mm px_per_mm [mem]"""
import os, sys, time, tracemalloc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tool import Tool
import algorithms as A
import cutting_load as CL

W_mm, H_mm, ppm = map(float, sys.argv[1:4])
H, W = int(H_mm * ppm), int(W_mm * ppm)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) / ppm
depth = np.clip(0.55 + 0.35 * np.sin(xx / 9) * np.cos(yy / 12)
                + 0.15 * np.sin((xx + yy) / 5), 0, 1).astype(np.float32)
del yy, xx
tool = Tool("End Mill", 6.0)
t0 = time.perf_counter()
tp = A.compute_level_clearing_toolpath(depth, 256, tool, 3.0, 2.0, 10.0, W_mm, H_mm,
                                       "Onion Skin (Inside-Out)")
print(f"step computed in {time.perf_counter() - t0:.1f}s, "
      f"{tp.get_stats()['cut_distance_mm'] / 1000:.1f} m of feed moves")
CL._get_kernel()
grid = []
if len(sys.argv) > 4:
    tracemalloc.start()
t0 = time.perf_counter()
tr = CL.simulate_load(tp, tool, (W_mm, H_mm), "Bottom-Left", 10.0, make_room=grid.append,
                      progress=lambda p, m="": m and print(f"{time.perf_counter()-t0:6.1f}s  {m}"))
if len(sys.argv) > 4:
    print(f"map {grid[0] / 1e6:.0f} MB, peak {tracemalloc.get_traced_memory()[1] / 1e6:.0f} MB")
t0 = time.perf_counter()
lines, _ = CL.colour_runs(tr, tr.load, 18.0)
size = sum(v.nbytes for v in vars(tr).values() if isinstance(v, np.ndarray))
print(f"{len(tr.load)} records, {size / 1e6:.1f} MB; {len(lines)} lines in "
      f"{time.perf_counter() - t0:.2f}s")
