# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

bm2gcode converts a depth map (image or STL mesh) into CNC G-code for relief carving, via an adaptive multi-step workflow (roughing, finishing, cutout, pocketing, level clearing, etc.), plus an Undercut step that cuts sideways under the overhangs of STL sources. It's a Tkinter desktop app. `README.md` is the authoritative spec for every user-facing parameter and for how each algorithm's pipeline works internally (Raster Scan, Contour, V-Carving, Cutout, Pocket, Level Clearing, Registration Holes, Undercut, dress-ups) — read the relevant section there before touching an algorithm, since the pipeline stage order and the reasoning behind it (e.g. why climb/conventional locking restricts reordering differently per algorithm, or how Cutout's through-cut channel works) is documented in detail and easy to get subtly wrong by guessing from code alone.

## Commands

Run the app:
```
python bm2gcode.py
```

Run tests (plain assert-based scripts, not pytest — each prints `ok`/`FAIL` per case and exits nonzero on failure):
```
python tests/test_dressup.py
python tests/test_layers.py
python tests/test_algorithms.py
python tests/test_tool.py
python tests/test_tool_library.py
python tests/test_machine_defaults.py
python tests/test_grey_morphology.py
python tests/test_undercut.py
python tests/test_erosion_cache.py
python tests/test_widgets.py
python tests/test_staleness.py
python tests/test_view_raster.py
python tests/test_unit_map.py
```
There is no test runner config, build step, or lint config in this repo.

Dependencies (no requirements.txt/pyproject.toml — install manually): `numpy`, `scipy`, `scikit-image`, `matplotlib`, `tkinter`. Optional: `numba` (compiled grey morphology in `grey_morphology.py`; scipy fallback when missing), `psutil` (memory readings for `erosion_cache.py`; `/proc/meminfo` or the Windows API otherwise).

## Architecture

Entry point `bm2gcode.py` creates the Tk root and `app.GCodeGeneratorApp`, forcing `LC_NUMERIC=C` so matplotlib's locale switch doesn't break Tk spinbox float parsing.

Module responsibilities:
- **`app.py`** — the Tk UI (`GCodeGeneratorApp`): canvas/source/step tabs, menus, view rendering. Orchestrates the other modules; holds no algorithmic logic of its own.
- **`view_raster.py`** — the 2D view's screen-resolution rasters (no Tk code): `raster_window` picks the part of the canvas around the visible area and the block size f (canvas pixels per screen pixel, blocks anchored at pixel (0, 0)), `covers` tells whether the drawn raster still serves the current limits, `block_reduce` takes block means (or "any" for masks) in bounded bands, and `extent` places the result. The axes stay in full-resolution canvas pixels, so overlays, zoom/pan and the coordinate readout never see the reduction; `app.py`'s `_start_view_raster`/`_refresh_view_raster` draw through it, shading and the overhang overlay included, and refresh after zoom, pan or resize pause.
- **`widgets.py`** — reusable/standalone Tk dialogs and controls (`SettingsDialog`, `DressUpDialog`, `ExportToolpathDialog`, `ImportSTLDialog`, `ProgressDialog`, `LabeledEntry`, etc.).
- **`constants.py`** — static option lists (`ALGORITHMS`, `TOOL_PROFILES`, `BLEND_MODES`, ...), the `DEFAULTS` dict backing every parameter's initial value, and the default G-code preamble/postamble.
- **`layers.py`** — the `Layer` dataclass and depth-map compositing: resampling a source onto the canvas grid (`resample_layer`) — or, for an STL source rasterized directly on the canvas grid at its placement (`place_stl_layer`, cached on the layer as a `PlacedRaster` while its `placement_key` matches; built after every structural change and before a step is computed), using that exact raster instead; an STL layer is placed by its mesh's mm size (`native_extent`), so its preview raster's pixel count never affects the result, per-layer Mirror across the stock flip axes, depth/grayscale polarity conversion (`to_depth`/`from_depth`), and blending multiple sources into one depth map (`composite`). Also the undercut `Gaps` (air below each canvas pixel's top surface) built from STL layers' dexels by `composite_gaps`, which adopts a layer's gaps only where that layer alone produces the composite's top surface. `overhang_masks` splits gap pixels into enclosed (solid below, above full depth) and open-bottom (air down to full depth) for the View → Show overhangs overlay.
- **`stl_mesh.py`** — STL loading (binary and ASCII, no external mesh library), rasterizing a mesh into a heightmap for use as a `Layer`, and into `Dexels` (every surface crossing of each pixel's vertical line through the mesh) for the Undercut step.
- **`tool.py`** — the `Tool` dataclass (profile, diameter, V-bit angle, a Custom profile's radial curve, and the neck/shank/head geometry of the undercut profiles Lollipop, T-Slot and Dovetail — `UNDERCUT_FIELDS` says which apply to which), plus `undercut_geometry_error` and `tool_code` (the short tool name on step tabs, e.g. `EM6`, `VB60°`).
- **`tool_library.py`** — the user-wide tool library (no Tk code): `ToolLibrary`/`ToolDef`/`Material`/`CuttingData`, JSON load/save at a per-user path (atomic save; a damaged file is moved to `.bak` and reseeded), import merging, and the pure step-field mapping used by the step tab — `step_values_from`, `sync_state` (compares only the step-down field the algorithm family reads), `update_cutting_from_step` (never changes geometry). Steps copy library values and store only a link (`library_tool_id`/`_name`/`_material_id`), so projects stay self-contained.
- **`erosion_cache.py`** — `ErosionCache`, the app's achievable-depth surface cache (no Tk code): a dict-like LRU keyed by tool signature that the algorithms read and fill through their `erosion_cache` parameter. Entries are uint16 codes (`unit_map`; Undercut's tool-centre surface stays float32). It never holds more than half of RAM, evicts while storing would leave less than a quarter available, and `make_room(nbytes)` (called by `_compute_step_work` with `STEP_PEAK_BYTES_PER_PX` × canvas pixels) frees room before a step computes. Readers recompute on a miss, so eviction only costs time.
- **`machine_defaults.py`** — the user-wide default machine settings (the Settings dialog's values; no Tk code): JSON load/save next to the tool library (atomic save; a damaged file is moved to `.bak` and the built-in values are used). They seed the startup project, every New Project, and any setting missing from an opened project; a project's own saved settings always win.
- **`algorithms.py`** — the seven toolpath algorithms (`compute_raster_toolpath`, `compute_contour_toolpath`, `compute_vcarve_toolpath`, `compute_cutout_toolpath`, `compute_pocket_toolpath`, `compute_level_clearing_toolpath`, `compute_registration_holes_toolpath`) plus shared machinery (Level Clearing reuses Pocket's per-region infill and per-pass ordering/linking via `_start_pocket_infill`/`_order_and_link_pocket_pass`, which take a regions object: `_LabeledRegions` (Pocket, one label array) or `_LevelRegions` (Level Clearing: one uint8 map of how many nested levels reach each pixel, each level keeping only region boxes and seed pixels; masks are rebuilt by labelling a region's box); infill segments are (N, 3) arrays until their region is ordered (`_point_list`); the regions of a pocket, and of all Level Clearing levels, compute in parallel on a `_RegionRunner` thread pool bounded by CPU count and available memory, and are collected in label order so results don't depend on scheduling): tool-accessibility morphological opening, multi-pass depth-slicing, path ordering (greedy + 2-opt; Contour rings top-down per feature along the contour graph and Onion Skin chains along each region's level graph — outer boundary and each hole a track of their own — both through `_LevelGraph`, whose material/air labels are uint16 with an int32 fallback (`_compact_label`), and `_order_by_precedence`), geodesic terrain linking, RDP simplification. This is the core of the project — see `README.md`'s "Technical Details" section for the pipeline stages before modifying.
- **`grey_morphology.py`** — `grey_erosion`/`grey_dilation`/`grey_opening`/`binary_erosion`/`binary_dilation` with `scipy.ndimage`'s results but memory bounded for large kernels (row-by-row decomposition; scipy's own offset table grows with r⁴). Output rows run in parallel tiles on a thread pool; with numba installed, non-flat structures go to a compiled parallel kernel (bit-identical to scipy; it visits offsets by falling structure value and finishes each 16-pixel output block early once a windowed lower bound of the input proves no remaining offset can lower it; `USE_NUMBA` switches it off), and `banded_grey_erosion`/`banded_grey_dilation` combine several inputs with their own footprints in one pass. The binary operations are the flat grey ones on a mask padded with False, which keeps scipy's "outside is False" border. `algorithms.py` imports these instead of scipy's — use them for any new grey morphology and for binary morphology with a tool-sized or larger structure.
- **`undercut.py`** — the Undercut algorithm (`compute_undercut_toolpath`): per depth level, the free set from the floor/ceiling of each pixel's gap grey-eroded/dilated with the tool's lower/upper profile (`build_undercut_kernels`), unioned with the plunge-accessible set (clear sky); rings from open sky to the waterline; lead paths to clear sky via `skimage.graph.MCP_Geometric`. Its `ToolPath.undercut_reach` (head radius around every position where the tool fits) colours reached overhangs in that overlay. Reuses helpers from `algorithms.py` and `grey_morphology.py`; read README.md's "Undercut Pipeline" before modifying.
- **`dressup.py`** — the four per-step G-code dress-ups: ramp-in, back-off-before-retract, arc-rounded rapid corners, and Cutout tabs (`RampSettings`/`BackoffSettings`/`ArcSettings`/`TabSettings` + `generate_ramp`/`compute_backoff_point`/`generate_corner_arc`/`apply_tabs`). Tabs alter cut geometry (consumed inside `algorithms.py`'s Cutout pipeline); the other three only alter G-code emission (consumed by `toolpath.py`).
- **`unit_map.py`** — normalised maps in [0, 1] as uint16 codes, round(v · 65535) (no Tk code): `encode`/`decode`/`quantize`. A step's `result`/`accessible`/`alpha` and the erosion cache's surfaces are stored this way, at half the memory of float32. Every erosion-cache write site encodes its surfaces and goes on with the decoded values whether or not a cache is passed, so a cache hit, a miss and no cache plan identically; `algorithms._stored_surface` lets a step's `accessible` share the cached codes when it is passed on unchanged. Thresholds against stored maps must allow half a code step.
- **`toolpath.py`** — `ToolPath`: holds computed segments/result map (`result`, `accessible` and `alpha` are properties: assigning encodes to uint16, reading decodes a new float32 array; `result_u16` etc. are the stored codes, for None checks and sharing), emits G-code (`to_gcode`), applies the three emission-time dress-ups, and computes run-time/distance stats; also carries the `input_fingerprint`/`compute_serial`/`prior_serial` the app sets when it computes the step.
- **`staleness.py`** — whether computed steps are current (no Tk code): `fingerprint` (stable digest of a step's own inputs — params, dataclasses, arrays) and `step_currency`, which tells *result current* (own inputs unchanged and computed against the present, current previous toolpath — transitive, since every algorithm folds the previous result into its own) from *cuts current* (own inputs unchanged, plus the prior check only where the step's cuts read the previous toolpath). The app builds the inputs (`_step_fingerprint`, `_depth_inputs_key`, light-mode `_gather_step_params`), polls the info-line markers once a second, and `_run_steps` computes chains/Compute All of only the outdated steps.

Data flow: sources (`layers.py`/`stl_mesh.py`) → composited depth map → an algorithm in `algorithms.py` (gated by a step's Process Region mode against the prior step's result map) → a `ToolPath` (`toolpath.py`) → optionally dressed up (`dressup.py`) → G-code. Undercut steps additionally take the composited gaps (`layers.composite_gaps`) into `undercut.py`; their segments start and end in clear sky, and ramp-in/back-off are never applied to them.

## Code style

- Comments must describe only what the code currently does — never phrase them relative to a prior version (no "now does X", "changed to Y", "removed Z", "also handles..."). Write as if the code had always been this way.

## Git

- Commit directly to `main`; never create a branch for a commit.
