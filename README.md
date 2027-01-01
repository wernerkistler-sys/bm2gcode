# bm2gcode

bm2gcode converts a depth map into CNC G-code for relief carving. The depth map is composited on a **canvas** from one or more **sources** — grayscale images and/or 3D meshes (STL) — each independently positioned, scaled, rotated, and blended together.

The central idea is an **adaptive multi-step workflow**. This allows multiple cutting steps to be defined using different algorithms and tools. Each step can be configured to process only the residual material left behind by previous steps, such as material that the previous step failed to remove, or regions that the previous tool geometry could not access. This makes it easy to combine strategies. For example, a large end mill could be used to rough out flat regions, followed by a ball bit to target curved surfaces, then a V-bit to cut fine details that the ball bit could not reach, and finally a Cutout pass to free the finished part from the surrounding stock. Each step can also choose which sources on the canvas it sees, so different steps can carve different subsets of the same composition.

A depth map holds one height per point, so it can't describe an overhang. For STL sources, the **Undercut** step goes beyond that: with a cutter whose head is wider than its neck (a lollipop, T-slot or dovetail cutter), it reaches sideways under overhangs that no vertical plunge can reach — see [Step / Operation / Undercut](#step--operation--undercut).

Generated toolpaths can be refined with optional **tool path dress-ups**: ramp-in eases the tool into the stock with a zig-zag descent instead of a straight plunge, back-off pulls the tool away from a just-cut wall before retracting to avoid rubbing marks, arc-rounding smooths a rapid move's sharp corners so the machine doesn't have to stop twice per rapid, adaptive feed slows the tool down where a load simulation finds high cutting load or a wall hit, and — for Cutout steps only — tabs leave short uncut bridges around the perimeter so the finished part stays attached to the surrounding stock. Each step has its own dress-up settings, configured via the **Dress-up…** button on that step's tab; a newly added step inherits the dress-up settings of the step it was added after.

A set of visualization modes supports strategy planning. In addition to the 3D toolpath preview, available views include the simulated surface after each step, the material not removed by a step, regions inaccessible to the tool geometry, and a binary processing mask showing which areas the current gating configuration will cut. These views, together with the estimated machining time for each step, allow users to optimize the cutting strategy for a particular depth map.

![bm2gcode screenshot](docs/screenshot.png)

---

## Installation

**Requirements:** Python 3.8+, `numpy`, `scipy`, `scikit-image`, `matplotlib`, `tkinter` (bundled with most Python distributions).

Optional: `numba`, which computes tool accessibility and the Undercut step several times faster (`pip install numba`). Without it the same results are computed with scipy alone. Optional: `psutil`, which reports the free memory that the cache of tool accessibility surfaces adapts to; without it, the app reads it from the operating system directly on Linux and Windows, and elsewhere limits the cache to 1 GB.

Optional: `sv-ttk`, the Sun Valley theme, which gives the window a modern flat look in dark or light (`pip install sv-ttk`; switch under View → Theme). Without it the app uses Tk's built-in `clam` theme, always light.

```bash
git clone https://github.com/wernerkistler-sys/bm2gcode.git
cd bm2gcode
pip install numpy scipy scikit-image matplotlib
python bm2gcode.py
```

---

## Quick Start

1. **File → Open Source…** (Ctrl+O) — load a grayscale image or an STL mesh; the file's extension decides which. This creates the canvas's base source and, for an image, sizes the canvas to it; for an STL, an orientation dialog lets you populate the canvas's physical size from the mesh's bounding box.
2. Review the **Canvas** section — physical width/height, precision, max cut depth, and other canvas-wide settings (see [Canvas](#canvas) below).
3. Optionally add more sources with **Add Source** (on any source's own tab) and arrange them with each source's Offset, Rotation, Scale, and Blend mode (see [Sources](#sources) below).
4. Configure one or more **steps** — choose algorithm, tool, region targeting, and which sources it should see for each.
5. **Steps → Compute All Steps** (F6) — generate toolpaths.
6. Use the **View** menu (hotkeys Ctrl+0–Ctrl+9) to inspect the 3D path, simulated result, residual depth, processing mask, etc.
7. **File → Export Toolpath…** — save a `.nc` G-code file for your CNC machine.

Save your work at any time with **File → Save Project** (Ctrl+S), which writes to the project's own file (asking for a file name only while the project is still untitled), or under a new name with **File → Save Project As…** (Ctrl+Shift+S); reload it later with **File → Open Project…** (Ctrl+Shift+O). The window title shows the project file's name, prefixed with `*` while there are unsaved changes. Project files store the canvas, every source's placement, all step configuration, and a path back to each source's original image or STL file (re-rasterized with the same settings on reload).

---

## Parameter Reference

### Canvas

The Canvas section is the sidebar's first foldable section, above the Sources section. Its settings are canvas-wide — shared by every source and every step, not tied to any one of them.

| Parameter | Description |
|---|---|
| Width / Height | Physical size of the carving area, in mm. The **Lock** checkbox next to Height maintains the current aspect ratio when either field changes; uncheck it to set width and height independently. Changing Width/Height rescales every source's offset so the composed layout is preserved (Scale needs no rescaling — see Scale below), and warns first if the resulting pixel grid would be very large. |
| Min. px/mm | The floor on the canvas's working depth-map grid density. If no image source is present (an STL-only or empty canvas), this is the grid density, exactly. If one or more image sources are present, the canvas may automatically use a *finer* density — up to whatever the highest-resolution visible image actually offers, bounded by Max Megapixels — so imported detail isn't thrown away; it never goes coarser than this floor. See **Effective resolution** below for what was actually chosen. |
| Max Megapixels | Upper bound on the canvas's total pixel count (Width × Height at the chosen density), so a high-resolution image (or a small physical canvas) can't blow the working grid up indefinitely. Applies whether or not an image source is present — if Min. px/mm alone would already exceed it for the current Width/Height, you're asked to confirm before proceeding. |
| Effective resolution | Read-only: the pixel grid size and density of the canvas, between the Min. px/mm floor and the Max Megapixels ceiling. It always shows the grid the displayed depth map is built on, and follows every change of the canvas or of an image source's Scale as it happens. |
| Max cut depth | Maximum cut depth in mm. The pixel representing full depth (black when z=0 colour = "white", white when z=0 colour = "black") is carved to this depth. |
| Material | The workpiece material, chosen from the [Tool Library](#tool-library)'s materials. It decides which cutting data a step linked to a library tool receives. Choosing a different material lists the linked steps and asks which of them should receive that material's cutting data; nothing changes without confirmation. Saved with the project. |
| Stock margin | Flat uncarved border around the canvas, in mm. It's added in whole pixels at the canvas's own resolution, so each side may come out up to half a pixel wider or narrower than entered; the carving keeps its exact scale. |
| Margin depth | How deep to cut the stock margin, in % of Max cut depth or in mm (see [Depth fields in % or mm](#depth-fields-in--or-mm)). |
| Background depth | Depth given to any canvas pixel that no source covers, in % of Max cut depth or in mm (see [Depth fields in % or mm](#depth-fields-in--or-mm)). |
| z=0 colour | Which pixel colour represents the uncut surface. "white": white = surface (z = 0), black = deepest cut. "black": the reverse. |
| G-code origin | Which corner — or the center — of the work area corresponds to X0 Y0 in the G-code output. Toolpaths run through pixel centres, so a corner origin is the centre of that corner's pixel: half a pixel (0.5 / px per mm) in from both stock edges, which is where to zero the machine, not on the stock's corner itself. Center is the stock's exact centre. |

While the canvas has no source, the Sources section shows an **Add Source** button in place of its notebook, which establishes the base source — see [Sources](#sources).

#### Depth fields in % or mm

Margin depth, Background depth, a source's Depth range and a step's Z range give a depth either in % of Max cut depth or in mm. Click the unit tag next to the field (`%` or `mm`) to switch it to the other unit; the value is converted, so it means the same depth. Typing a value with a unit, such as `12mm` or `40 %`, switches the field to that unit as typed; a plain number is read in the field's current unit. Both bounds of a range share one unit. A field keeps its unit: an mm value stays the same number of mm when Max cut depth changes, while a % value stays the same share of it. A typed mm value is capped at Max cut depth, and an mm value left deeper than a later, smaller Max cut depth counts as full depth. The unit is saved with the project.

---

### Sources

Each source — an opened image or imported STL — gets its own tab in the Sources section's notebook, labeled with its stack position and name (e.g. `1: photo.png`, `2: logo.stl`), in stack order from bottom to top. A source's tab holds its compositing properties:

| Parameter | Description |
|---|---|
| File | The source's file name (hover for the full path). Clicking it opens a file dialog that loads a different image or STL file into this source, keeping every other setting on its tab, its stack position, its per-step visibility and the canvas size; the tab takes the new file's name and computed toolpaths are reset. Replacing with an STL shows the [Import STL](#import-stl) orientation dialog without the Physical Size section, preset to the source's current rotation, and rasterizes the mesh at the source's current Scale. |
| Offset X / Offset Y | Position relative to the canvas center, in mm. +X is right, +Y is up. |
| Rotation | Counter-clockwise rotation, in degrees. |
| Scale | Size as a percentage of the canvas's own physical size, aspect-preserving: at 100%, the source is inscribed in the canvas rectangle along whichever of its own axes binds ("contain"), independent of the source's native resolution or the canvas's pixel density. An STL source's default Scale reproduces the mesh's true physical size (see [Import STL](#import-stl)). |
| Mirror | Reflects the placed source across one of the stock flip axes used by the [Registration Holes](#step--operation--registration-holes) step, for setting up the back side of a two-sided job: **Vertical axis** or **Horizontal axis** (the stock's centre lines), or **Diagonal (+45°)** / **Diagonal (−45°)** (the 45° line through the G-code origin, in that direction). The reflection is applied after Offset/Rotation/Scale, so an offset source's position is mirrored along with its content. A back-view depth image (rendered from behind the object), or an STL imported rotated 180° about the matching axis, is already in flipped orientation and needs no mirror; Mirror is for back-side depth maps drawn in top-view coordinates. None by default. |
| Blend mode | How this source combines with everything beneath it — see below. The bottom-most source in the stack always reads "Replace (base source)" and can't be changed, since there's nothing under it to blend with. |
| Opacity | How strongly this source's blended result replaces what's beneath it, as a percentage; 0 hides it. |
| Depth range | Remaps this source's black/white pixels into a depth range, min – max, each in % of the canvas's Max cut depth or in mm (see [Depth fields in % or mm](#depth-fields-in--or-mm)): white maps to min and black to max. Setting max below min flips the source's polarity. |
| Visible | Whether this source is included in the depth map for the *currently selected step* — see [Per-step source visibility](#per-step-source-visibility) below. |

**Blend modes**, applied in depth-space (0 = surface, 1 = full depth) against the composite of everything below:

| Mode | Result |
|---|---|
| Replace | This source's surface (depth value) outright. |
| Merge high | The higher of the two (whichever surface is shallower). |
| Merge low | The deeper of the two (whichever surface is deeper). |
| Add | Base depth − this source's depth (raises the surface). |
| Subtract | Base depth + this source's depth (deepens the surface). |

Each source tab also has **Duplicate** (clones the source and inserts the copy right after it), **Add Source** (inserts a newly opened source immediately after this one in the stack), and **Remove this source** (removes it — including the last remaining source, which leaves the canvas empty until a new one is added; canvas settings are unaffected).

---

#### Per-step source visibility

Each step has its own Visible/hidden choice for every source on the canvas: when a step tab is selected, each source's **Visible** checkbox shows and edits that step's own setting rather than a canvas-wide one, so different steps can carve different subsets of the same source stack — for example, one step carving a photo while a second step carves an overlaid logo, or a finishing step that excludes a source a roughing step included. A newly added step inherits the visibility of the step it was added after.

---

### Steps

Each cutting step appears as a tab labeled with its number and a short name for its tool: a two-letter profile code followed by the diameter in mm, or for a V-bit its included angle — `EM` End Mill, `BM` Ball, `VB` V-Bit, `SP` Custom, `LP` Lollipop, `TS` T-Slot, `DT` Dovetail (e.g. `1 EM6`, `2 BM3.175`, `3 VB60°`; for undercut tools the diameter is the head's). The label follows the step's Profile, Diameter and V-bit angle as they change. Use the **Add step** and **Remove this step** buttons at the bottom of each tab, or the **Steps** menu, to manage the sequence; **Add step** inserts a step after the current one, and **Steps → Add Step Before Current Step** inserts one before it (the only way to put a step ahead of Step 1). A new step copies all settings — including dress-up — from the step that was current when it was added. Removing a step asks for confirmation first; the last remaining step can't be removed. The **Dress-up…** button opens that step's tool path dress-up settings (see [Step / Dress-up](#step--dress-up) below). Each tab also contains an **Operation** group and a **Tool** group.

---

#### Step / Operation

**Algorithm** selects the cutting strategy. The parameters displayed below the selector adapt to the chosen algorithm.

| Algorithm | What it does | Typical use |
|---|---|---|
| [Raster Scan](#step--operation--raster-scan) | Sweeps the tool in parallel lines (or a rectangular coil or rounded spiral), following the depth map's relief along each line. | Roughing and finishing of general 3D reliefs. |
| [Level Clearing](#step--operation--level-clearing) | Clears the relief level by level, top-down: at each level, a flat Pocket infill of every area the tool can reach that deep. | Fast roughing of reliefs and deep cavities, ahead of a Raster Scan or Contour finish. |
| [Pocket](#step--operation--pocket) | Clears a flat-bottomed recess at a fixed Target depth with onion-skin or zig-zag infill. | Flat recesses, or facing/flattening the whole stock. |
| [Contour](#step--operation--contour) | Cuts the relief as stacked iso-depth (waterline) contours, level by level. | Roughing terraced reliefs; finishing steep walls a raster leaves stepped. |
| [Scallop](#step--operation--scallop) | Cuts the relief in one pass along rings a constant distance apart measured on the surface, so steep and flat areas get the same finish. | Ball-nose finishing of reliefs with both steep and flat areas, after roughing. |
| [V-Carving (Depth Map)](#step--operation--v-carving) | Runs a V-bit or ball-nose along the medial axis of the carved region, with cut depth taken from the depth map. | Engraving where the depth map itself encodes the desired depth. |
| [V-Carving (Sub-pixel)](#step--operation--v-carving) | As Depth Map, but with a smoother centreline traced from the region's sub-pixel boundary. | Curved or flowing artwork where a pixel-grid centreline looks jagged. |
| [V-Carving (Feature Width)](#step--operation--v-carving) | Runs along the centreline, with cut depth set by the feature's local width so the V-bit's flanks touch both edges. | Classic V-carved lettering and line art. |
| [V-Carving (Hybrid)](#step--operation--v-carving) | Feature Width's centreline plus waterline contour rings that clear features too wide for the V-bit to fill in one stroke, down to Max cut depth. V-Bit only. | V-carved lettering and artwork with wide strokes or open areas, leaving sharp V-shaped walls and corners. |
| [V-Carving Clean-up](#step--operation--v-carving-clean-up) | Pocket-clears the flat floor that a preceding V-Carving (Hybrid) step's V-bit couldn't reach, without touching its sloped walls. | Flattening the bottom of wide V-carved areas with an end mill. |
| [Undercut](#step--operation--undercut) | Cuts sideways under the overhangs of STL sources in rings at each depth level, with a cutter whose head is wider than its neck (Lollipop, T-Slot or Dovetail), plunging and retracting only in open sky. | Undercut walls, lips and dovetail grooves no vertical plunge can reach. |
| [Cutout](#step--operation--cutout) | Cuts straight down around the outer silhouette, through the full stock thickness, with optional tabs. | Freeing the finished part from the stock. |
| [Registration Holes](#step--operation--registration-holes) | Bores pin holes symmetric about a flip axis, independent of the depth map. | Aligning the stock for two-sided milling. |

---

##### Step / Operation / Raster Scan

Sweeps the cutter in parallel lines across the material. 

| Parameter | Description |
|---|---|
| Step-over | Lateral spacing between scan lines, as a percentage of tool diameter. |
| Line offset | Shifts alternate scan lines by this percentage, so that the in-between lines can be cut in a separate step with a different setting. |
| Scan direction | Horizontal, Vertical, Diagonal (45°), or Diagonal (135°) scan in parallel lines at that angle. Coil (Outside-In) or Coil (Inside-Out) instead traces the work area as one continuous coil of shrinking (or growing) concentric rectangles, without lifting the tool between rows and columns — see [Coil raster pattern](#coil-raster-pattern). Spiral (Outside-In) or Spiral (Inside-Out) is one continuous curve without the coil's sharp corners: a round linear spiral at the centre that gradually morphs into the work area's rectangle toward its edge — see [Spiral raster pattern](#spiral-raster-pattern). |
| Z range | Depth band of the step, min – max in % of Max cut depth or in mm (default 0 – 100 %, the whole depth; see [Depth fields in % or mm](#depth-fields-in--or-mm)); shown in the [Process Region](#step--operation--process-region) group below Z-threshold. The tool tip never goes deeper than max: where the relief is deeper, the step clears flat at max, as a tool too short to reach further would. Scan lines are cut only where the tool tip goes deeper than min, and the step-down passes start at min, so material above min is assumed to be removed already by an earlier step. The step's result map is simulated from its actual moves, so a following step sees exactly what the band left. Its accessible surface (used by the "Inaccessible by prior tool" modes) is capped at max, but can't record that nothing above min was cut, so after a step with min > 0 prefer the "Residual from prior step" modes. Setting min = max cuts one flat pass at that depth wherever the relief is deeper; 0 – 0 faces the whole stock surface at Z 0. The Processing Mask view doesn't show the band. |
| Cut direction | Climb or Conventional forces every scan line to travel in one consistent direction relative to the spindle rotation, at the cost of some travel-time optimisation — see [Climb / conventional cut direction](#climb--conventional-cut-direction). Either leaves direction unconstrained, so path ordering is free to reverse segments for shorter travel. For a Coil or Spiral scan direction, Climb/Conventional instead pick which way the coil winds (clockwise or counter-clockwise) rather than reversing individual lines. |

---

##### Step / Operation / Level Clearing

Roughs the relief as a stack of flat pockets. The levels lie Z increment apart, from the top of the Z range down to the deepest point the tool can reach. At each level, every position where the tool can be centred and reach that depth is cleared flat with [Pocket](#step--operation--pocket)'s infill. The area a level clears always lies inside the area the level above it cleared, so each level removes at most one level spacing of material, in a single pass. All cutting happens at constant depth, and the infill follows the outline of each level's area, which shrinks as the levels go deeper. Slopes are left as terraces at most one level spacing high, so a Raster Scan or Contour step usually follows to finish them.

Each separate area is cleared to the bottom before the tool moves to the next: after a level's area, the tool continues into the areas below it, nearest first. Within one area, the infill is ordered and linked as in Pocket; short links follow the floors already cleared instead of rising to the stock surface. The tool retracts between areas.

| Parameter | Description |
|---|---|
| Z increment | Spacing of the levels (mm). The field is shared with Contour; switching a step to Level Clearing sets it to the step's Max step-down. The deepest level is always the deepest depth the tool can reach, so with uniform levels the bottom spacing may be smaller. |
| Adaptive (checkbox beside Z increment) | Moves levels onto flat floors. Each level, except the deepest, owns the depths from halfway to the level above it to halfway to the level below. If a flat floor lies in that range, the level moves onto it (onto the floor with the most area, if there are several), so the floor is cut exactly to its depth instead of keeping up to one level spacing of stock. A floor counts when the tool can sit on it over an area about 1.5 tool diameters across. The number of levels doesn't change, and levels with no floor near them stay where uniform levels would be. That makes Adaptive a refinement after a uniform step: with the same Z increment and **Avoid cutting air** on, the levels the first step already cut are air and get removed, and only the moved levels cut. |
| Z range | Depth band of the levels, min – max in % of Max cut depth or in mm (default 0 – 100 %; see [Depth fields in % or mm](#depth-fields-in--or-mm)). Every level lies deeper than min and no deeper than max. Material above min is assumed to be removed already by an earlier step. Setting min = max clears only that single level, if the tool reaches it; 0 – 0 faces the whole stock surface at Z 0. |
| Step-over, Line offset, Scan direction, Cut direction | As for [Pocket](#step--operation--pocket), applied to each level's areas. Onion Skin (Inside-Out) suits roughing best: every level's material is enclosed on all sides, so the tool enters at the centre (with the [Ramp-in](#step--dress-up) dress-up) and works outward. |

Max step-down under [Step / Tool](#step--tool) is a hard limit on the level spacing: wherever Adaptive or Z range would leave two levels further apart, evenly spaced levels are added between them. Extra offset leaves stock on walls and floors, as in Contour. There's no Process Region selector, as for Pocket; with **Avoid cutting air**, the parts of each level that an earlier step already cleared are removed, so a second Level Clearing step only takes off what the first left, for example with a smaller tool in the corners.

---

##### Step / Operation / Pocket

Clears a flat-bottomed recess: every position where the tool can be centred and still reach Target depth without its own footprint overhanging shallower material is treated as the pocket's interior, and that interior is cleared flat at Target depth with onion-skin rings that follow the pocket's own outline, or with zig-zag scan lines — the tool centre naturally stays a full tool-radius clear of any boundary, the same way Contour's own iso-depth contours do. Unlike Raster Scan, Contour, and V-Carving, the pocket floor is flat rather than following the depth map's own relief detail, and unlike Cutout, only the interior is cleared — no wall-finishing pass is cut around the pocket boundary, and the tool-radius clearance leaves interior corners rounded rather than sharp, the way any pocketing operation with a finite tool radius does. When the depth map contains more than one disjoint region at or beyond Target depth, each region is cleared independently, with its own infill fitted to that region rather than to the stock as a whole.

| Parameter | Description |
|---|---|
| Target depth | Depth (mm) defining the pocket floor and which positions count as pocket interior — the tool must be able to centre there and still reach this depth without its footprint overhanging shallower material. Used literally, including 0 (the default): since every reachable position clears a depth of 0, a Target depth of 0 makes the whole reachable surface pocket interior, cleared flat at Z=0 — a full-stock flattening/facing pass. Check **Auto** to disable manual entry and instead track the depth map's own actual deepest point in mm (the peak of the composited depth map times Max cut depth, kept in sync as sources or Max cut depth change) rather than a hand-typed value — this clears only the deepest region(s), the same result the old "0 = auto, use Max cut depth" convention gave whenever some pixel actually reached full depth. |
| Step-over | Lateral spacing between infill lines, as a percentage of tool diameter. |
| Line offset | Shifts alternate infill lines by this percentage, so that the in-between lines can be cut in a separate step with a different setting. |
| Scan direction | Onion Skin (Inside-Out) (the default) or Onion Skin (Outside-In) traces each pocket region with continuous chains of rings offset from that region's own boundary by Step-over (one chain shrinking inward from the outer boundary, one growing outward around each hole, until they meet), following the region's actual silhouette rather than a rectangular grid — see [Onion skin pocket pattern](#onion-skin-pocket-pattern). Zig-Zag (0°), (45°), (90°), or (135°) scan each pocket region in parallel lines at that angle, same as Raster Scan's own Scan direction, but wherever a gap between two lines can be bridged by walking the region's own boundary rather than a geodesic search, it is — see [Pocket Pipeline](#pocket-pipeline). Raster Scan's Coil and Spiral directions aren't offered: their geometry follows a rectangle rather than the pocket's outline. |
| Cut direction | Climb or Conventional forces every infill line to travel in one consistent direction relative to the spindle rotation, at the cost of some travel-time optimisation — see [Climb / conventional cut direction](#climb--conventional-cut-direction). Either leaves direction unconstrained. For an Onion Skin scan direction, Climb/Conventional instead pick which way each ring winds. |
| Boundary offset | Lateral-only push of the tool-centre path away from the pocket wall, beyond the minimum tool-radius clearance, in mm. 0 = tool tangent to that wall; larger values retreat the tool centre further from the wall, leaving more material uncut near the boundary. Same "away from the boundary" direction as Cutout's own Boundary offset field — see [Step / Operation / Cutout](#step--operation--cutout) — but with no vertical component, since Pocket's cut depth is already fixed independently by Target depth. Shown here instead of the shared Extra offset field under [Step / Tool](#step--tool). |

There's no Process Region selector for Pocket — Target depth is always applied to the full depth map, never to a prior step's residual or accessible surface, so what any prior step accomplished has no bearing on which pixels count as pocket interior.

See also [V-Carving Clean-up](#step--operation--v-carving-clean-up), which reuses this same pipeline against a substituted reference surface instead of the raw depth map.

---

##### Step / Operation / Contour

Traces the depth map as a stack of iso-depth contours, like topographic lines on a map. 

| Parameter | Description |
|---|---|
| Z increment | Vertical distance between contour levels (mm). |
| Adaptive (checkbox beside Z increment) | Distributes levels non-uniformly. Instead of equal Z spacing, levels are placed where many pixels share the same gray value ("plateaus"), so contour lines align with the flat areas of the depth map rather than spanning empty gray ranges. Where two levels end up further apart than Max step-down, evenly spaced levels are added between them. |
| Z range | Depth band of the contour levels, min – max in % of Max cut depth or in mm (default 0 – 100 %; see [Depth fields in % or mm](#depth-fields-in--or-mm)). Every level lies deeper than min and no deeper than max, and max itself is always a level. Material above min is assumed to be removed already by an earlier step. Use it to split one contour finish over two tools, e.g. 0 – 50 % with a short tool and 50 – 100 % with a longer one, or to keep a short tool above the depth it can reach — in mm, e.g. 0 – 12 mm for a tool that reaches 12 mm, which stays right when Max cut depth changes. Setting min = max cuts only that single level. |
| Lateral tolerance | Discards contour segments that lie within this distance (mm) of an adjacent deeper-level contour, removing redundant passes over areas already covered. |
| Cut direction | Climb or Conventional forces every contour to travel in one consistent direction relative to the spindle rotation, at the cost of some travel-time optimisation — see [Climb / conventional cut direction](#climb--conventional-cut-direction). Either leaves direction unconstrained, so path ordering is free to reverse segments for shorter travel. |

---

##### Step / Operation / Scallop

Finishes the relief along rings a constant distance apart, measured along the surface. Contour spaces its rings by depth, which leaves wide gaps on flat ground; Raster Scan spaces its lines in XY, which leaves wide gaps on walls. Scallop needs neither a slope limit nor a second step: with a ball nose of radius R and rings s apart, the cusps are about R − √(R² − s²/4) high on flat ground and on walls alike. Creases, such as the foot of a wall or a narrow valley, get an extra pass along their bottom.

Everything is cut in **one pass at full depth**, so rough the relief first. If the path meets more remaining material than **Max step-down**, the step still computes but warns. The field does nothing else here.

| Parameter | Description |
|---|---|
| Step-over | Distance between rings along the surface, as a percentage of tool diameter. For a ball nose, 20 % leaves cusps of 1 % of the diameter, 10 % of 0.25 %. Below two canvas pixels the step warns, as the rings then follow the pixel grid. |
| Start from | *Region edge*: the first ring runs along the edge of the stock (or of the processed region, holes included), and the rings work inward. Simple and mostly closed rings, but they cross walls at whatever angle they arrive, so the tool climbs and descends. *Depth contour*: the first ring is the depth map's contour at Start depth, and the rings spread uphill and downhill from it. Near that contour they follow walls almost level, as Contour does. |
| Start depth | Depth of the first ring with *Depth contour*, in % of Max cut depth or in mm (see [Depth fields in % or mm](#depth-fields-in--or-mm)). Choose a depth halfway up the walls that matter most. Parts of the region without a contour at this depth start from their own edge; if there is none anywhere, the step warns. |
| Cut direction | Climb or Conventional keeps the uncut side, away from the start, on a fixed side of the tool — see [Climb / conventional cut direction](#climb--conventional-cut-direction). Rings cut open by the edge of the stock then all run the same way, with a rapid back for each; Either lets them run back and forth and can save much travel. |
| Z range | As for [Raster Scan](#step--operation--raster-scan): the tool never goes deeper than max, and only areas deeper than min are covered. Shown in the [Process Region](#step--operation--process-region) group; the Processing Mask view leaves out what lies above min. |

---

##### Step / Operation / V-Carving

Uses a V-bit or ball-nose bit whose effective cutting width varies with depth to follow the features of the depth map. Four variants are available:

- **V-Carving (Depth Map)** — the tool follows the pixel mask; cut depth at each point is given by the depth map directly.
- **V-Carving (Sub-pixel)** — the mask boundary is traced as a smooth contour rather than a pixel-grid staircase before the skeleton is extracted. This produces smoother centrelines for curved or flowing features.
- **V-Carving (Feature Width)** — cut depth at each skeleton point is determined by the width of the feature at that point (the diameter of the largest inscribed circle). Best for line art, lettering, and narrow grooves where the V-bit should naturally fill the groove width. Note: the cut depth derived from feature width may exceed the depth map value at that pixel, but is always clipped to Max cut depth.
- **V-Carving (Hybrid)** — combines the Feature Width centreline with waterline contour rings. Where a feature is narrow, the centreline alone carves it, exactly as in Feature Width. Where a feature is wider than the V-bit can fill from its centreline at Max cut depth, Feature Width would cut a single deep groove and leave material standing on either side; Hybrid instead also traces contour rings around the feature at every pass level down to Max cut depth, each ring offset from the feature edge by exactly as far as the V-bit's cone reaches at that depth. The result is a V-shaped wall along every edge — with sharp corners preserved by the centreline — around a flat floor at Max cut depth. That floor, inside the deepest ring, is wider than the V-bit can clear; follow up with a [V-Carving Clean-up](#step--operation--v-carving-clean-up) step to flatten it with an end mill. Hybrid requires a V-Bit tool.

| Parameter | Description |
|---|---|
| Min feature width | Skips features narrower than this (mm). Features too narrow for the tool to enter cleanly are excluded from the skeleton. |
| Max feature width | Limits the maximum carved feature width (mm). "Auto" derives this limit from the tool geometry and Max cut depth — the widest feature the tool can reach at full depth. |
| Cut direction | V-Carving (Hybrid) only. Climb or Conventional forces every contour ring to travel in one consistent direction relative to the spindle rotation — see [Climb / conventional cut direction](#climb--conventional-cut-direction). Either leaves direction unconstrained. The centreline strokes are unaffected, since a centreline has no inside or outside wall to keep on a particular side of the tool. |

For V-Carving (Hybrid), the Max step-down and Final step-down fields under [Step / Tool](#step--tool) also set the spacing of the contour rings: one ring level per pass, from the first step-down down to Max cut depth (a single ring at Max cut depth when Max step-down is 0). If the V-bit's diameter is too small for its cone to reach one step-down before the shank would take over, computing the step shows a warning — the deepest centreline cuts in wide areas then can't be a clean V-taper.

---

##### Step / Operation / V-Carving Clean-up

Runs the exact [Pocket](#step--operation--pocket) pipeline described above — same parameters, same flat-floor infill — but targets the flat interior that a preceding **V-Carving (Hybrid)** step's V-bit couldn't reach: Hybrid mode traces waterline contours down to Max cut depth, but the floor inside the deepest ring, where a feature is wider than the V-bit's cone can reach at that depth, is never cleared (see [V-Carving Pipeline](#v-carving-pipeline)). Clean-up flattens exactly that leftover floor, with any tool — not necessarily the V-bit used for V-Carving.

The one difference from Pocket: Stage 1's achievable-depth erosion (see [Pocket Pipeline](#pocket-pipeline)) runs against the nearest preceding V-Carving (Hybrid) step's own idealized-V-bit achievable-depth surface instead of the raw depth map — i.e. Clean-up's tool-kernel erosion is applied a *second* time, on top of the V-bit's own. This makes the resulting boundary exact for any clearing tool profile (End Mill, Ball, or V-bit, at any angle or diameter): the clearing tool retreats exactly as far as its own geometry requires to avoid gouging the V-bit's actual sloped wall, never more and never less — a plain scalar offset can't express this in general, since how far a Ball or V-bit clearing tool must retreat depends on depth the same way the original V-bit's own reach did. Computing a Clean-up step with no preceding V-Carving (Hybrid) step in the sequence raises a validation error.

**Target depth** and **Boundary offset** keep their ordinary Pocket meaning and are both freely editable — Boundary offset is a genuinely optional *extra* margin layered on top of the already-exact boundary above, same as it is for Pocket. Target depth's literal-0 default means a fresh Clean-up step with Target depth untouched flattens its *entire* reachable surface at Z=0, not just the V-bit's leftover floor — check **Auto** (see [Step / Operation / Pocket](#step--operation--pocket)) to clear only the deepest reachable point(s) instead, which for a typical Clean-up step is exactly that leftover floor.

The tool used for Clean-up (profile, diameter, feed rate, etc.) is independent of the source V-Carving step's tool.

---

##### Step / Operation / Undercut

Cuts sideways under overhangs: the flank of a cone standing on its narrow end, the underside of a lip, a dovetail groove. A depth map keeps only the highest surface of each point, so it can't show these regions, and no other step can cut them. Undercut reads the step's visible STL sources themselves, finding every surface crossing of each pixel's vertical line through the mesh. It needs a cutter whose head is wider than its neck: a **Lollipop** (sphere on a neck), **T-Slot** (disc on a neck) or **Dovetail** (angled disc on a neck) — see [Step / Tool](#step--tool). Image sources carry no undercut geometry: they still shape the top surface but have no overhangs.

At each depth level, spaced Level step-down apart, the step cuts the material under the overhang in rings. It starts from open sky, moves one Step-over at a time toward the undercut wall, and ends with a waterline pass along the wall itself. Each chain of rings starts and ends with a sideways path at the level's depth out to open sky, so every plunge and retract happens where nothing is overhead. Levels are cut top-down, one undercut region at a time.

How far the tool reaches:

- **Sideways**: at most the head radius minus the neck radius beyond the overhang's edge, since the neck must stay clear of the overhang.
- **Down**: with a shank wider than the neck, only as deep below the stock top as Neck length allows. The shank must stay above all material.

Undercut regions the tool can't reach from open sky at their own depth are skipped, with a warning on the step's info line.

| Parameter | Description |
|---|---|
| Level step-down | Depth spacing between levels (mm). It isn't part of the [Tool Library](#tool-library)'s cutting data: choosing a library tool leaves it unchanged. |
| Z range | Depth band of the levels, min – max in % of Max cut depth or in mm (default 0 – 100 %; see [Depth fields in % or mm](#depth-fields-in--or-mm)), with the same level rule as [Contour](#step--operation--contour)'s: every level lies deeper than min and no deeper than max, and max is always a level; min = max cuts only that single level. |
| Step-over | Spacing between the rings at one level, as a percentage of the head diameter. |
| Cut direction | Climb or Conventional sets which way every ring runs, by the same rule as [Contour](#step--operation--contour) — see [Climb / conventional cut direction](#climb--conventional-cut-direction). Either keeps the contour's own direction for closed rings and enters an open stretch from whichever end is nearer, so consecutive stretches run back and forth. |
| Open undercuts | What to do with undercuts open below (amber in [Show overhangs](#view-menu)): air that reaches Max cut depth, which can also be machined from the back once the stock is turned over. Enclosed undercuts (magenta), with the source's own solid below them, are always cut. **Cut**: cut open undercuts like enclosed ones. **Skip, back uncut**: the back hasn't been machined yet, so the air of open undercuts is still wood and is treated as solid. The tool never enters it, so an enclosed undercut that can be reached only through it is skipped (with the unreachable warning). **Skip, back already cut**: the air of open undercuts is real air. The tool moves through it to reach enclosed undercuts, and its lead paths and links may cross it, but only positions where the head is in enclosed air are cut. |
| Min. overhang width | Air narrower than this many pixels is taken as solid (default 2 px; 1 keeps all air). A faceted mesh rarely makes a vertical wall exactly vertical: where a facet's corners at the top and bottom of the wall don't line up, the wall leans out a few hundredths of a mm, and the pixels whose centres land under that lean show a sliver of air. The tool would cut along such a wall at the slivers' depth. A gap is kept whole wherever, at some depth, it belongs to air a full width × width block of pixels across, so a real overhang keeps the thin air at its edges; air that is never that wide is dropped. With Open undercuts **Skip, …**, which cut only enclosed air, enclosed air must be that wide on its own: a sliver of enclosed air beside a wide region of air open below is dropped too. Raise it on a fine canvas, where a sliver spans more pixels; it can also drop a real overhang narrower than the width, such as a thin slot. [Show overhangs](#view-menu) shows the air this width keeps. |

The Tool group's **Extra offset** leaves that much stock on every surface, including the undersides of overhangs. Process Region, 2-opt and Avoid cutting air aren't offered. Ramp-in and back-off aren't applied either (see [Step / Dress-up](#step--dress-up)).

Run Undercut after the 2.5D steps that clear the stock from above. It cuts only what lies under overhangs and assumes the material above has already been removed. Its result map is the previous step's, unchanged: an undercut never lowers the highest material at any point, which is all a result map records. The STL meshes must be closed (watertight). Wherever a pixel's line through the mesh doesn't alternate cleanly between entering and leaving the solid, that pixel is treated as solid down from its top, and the step's info line says how many such pixels there are.

Compute time grows with the number of levels and with roughly the fourth power of the canvas density (px/mm), since every level runs two morphology passes with a tool-sized kernel. At the default 5 px/mm, a 60 mm part with 24 levels takes a couple of seconds.

---

##### Step / Operation / Cutout

Traces the outer perimeter of the depth map's silhouette and cuts straight down through the full stock thickness, freeing the finished part from the surrounding waste material — unlike Raster Scan, Contour, and V-Carving, which all follow the depth map's own relief detail. Restricted to an End Mill tool, since a straight vertical wall only makes sense with a flat-bottomed bit. Interior holes in the silhouette (e.g. the counter of a letter "O") are always filled before tracing, so only the outer perimeter of each shape is cut; cutting interior holes is not supported yet.

| Parameter | Description |
|---|---|
| Cut depth | Absolute total cut depth, in mm — independent of, and typically deeper than, Max cut depth, since this must cut all the way through the stock rather than follow the depth map's relief detail. |
| Max step-down | Maximum depth per roughing pass (mm). If Cut depth exceeds this, multiple passes are generated automatically. |
| Final step-down | Depth of a separate finishing pass (mm). 0 means no finishing pass. |
| Boundary offset | Lateral-only outward push of the tool-centre path beyond the minimum tool-radius clearance, in mm. 0 = tool tangent to the traced silhouette edge. |
| Cut direction | Climb or Conventional forces the perimeter cut to travel in one consistent direction relative to the spindle rotation — see [Climb / conventional cut direction](#climb--conventional-cut-direction). Either leaves direction unconstrained. |

There's no Process Region selector for Cutout, either — **Split level** is always applied to the full depth map, never to a prior step's residual or accessible surface, so what any prior step accomplished has no bearing on which pixels get cut. Split level is the depth-map split point between "the object" and "the background", in mm. Since depth map polarity — whether the object is the deeply-cut region or the shallow/uncarved region — depends on how the source was authored, both split directions are tried automatically; see [Cutout Pipeline](#cutout-pipeline) below.

---

##### Step / Operation / Registration Holes

Bores holes for registration pins, so the stock can be turned over and carved on its back side in exact alignment with the front. The holes are placed on the stock alone — the depth map, Process Region and prior steps play no part in where they go — and are symmetric about a chosen flip axis, so after flipping, the same pins fit the same holes. Hole depth is absolute and typically goes through the stock into the spoilboard: the pins then stay in the spoilboard while the stock is turned over. Restricted to an End Mill tool.

A hole the tool's own diameter is plunged straight down, pecked in Max step-down increments with a lift out of the hole after each peck to clear chips. A larger hole is bored as a helix: the tool spirals down along the hole wall, dropping at most Max step-down per revolution, finishes with one flat circle at full depth, then moves back to the hole centre before retracting. Max step-down is the shared field under [Step / Tool](#step--tool); there's no Final step-down.

| Parameter | Description |
|---|---|
| Flip axis | **Vertical axis**: two holes on the stock's vertical centre line, one near the bottom edge and one near the top. **Horizontal axis**: two holes on the horizontal centre line, near the left and right edges. **Diagonal**: an L of three holes, symmetric about the 45° line through the G-code origin — see below. |
| Diagonal direction | Which 45° line a Diagonal flip uses: +45° (rising to the right) or −45°. Shown only for a Center G-code origin; with a corner origin the direction follows from the corner (+45° through Bottom-Left/Top-Right, −45° through Top-Left/Bottom-Right). |
| Hole diameter | Finished hole diameter, in mm. Must be at least the tool diameter. |
| Hole depth | Absolute hole depth, in mm — independent of Max cut depth. |
| Edge inset | Distance from the stock edge (margin included) to each hole centre, in mm, measured like every stock coordinate from the outermost pixel centres, half a pixel inside the edge. **Auto** uses half the Stock margin — the middle of the margin strip, clear of the artwork — or 10 mm with no margin. |
| Spacing | Diagonal only: length of each arm of the L, from the corner hole to each arm hole, in mm. **Auto** uses the shorter stock side minus twice the Edge inset, so both arm holes sit the same inset from the edges as the corner hole. |
| Cut direction | Winding of a helical bore: Climb (and Either) run counter-clockwise, Conventional clockwise — for a clockwise spindle, counter-clockwise travel along an inside wall is climb milling. |

Hole placement is shown in the 2D views before computing, as dashed outlines with the flip axis drawn through them (toggle with **H** — see [View Menu](#view-menu)). The tab also shows a one-line reminder of how to set up the back side for the current flip axis and G-code origin. Holes aren't checked against the stock edges or the artwork; placement is left to the user.

**Two-sided milling workflow**

1. In the front-side project, add a Registration Holes step and run it with the rest of the front side. Its holes go into the spoilboard; set pins in them.
2. Flip the stock over the flip axis onto the pins. **Don't re-zero X/Y**: the pins locate the stock relative to the machine's unchanged zero. Re-zeroing Z is fine.
3. Carve the back side from a second project with the same Stock margin and G-code origin, and the same canvas Width/Height — swapped for a Diagonal flip on non-square stock. Give each back-side source whatever Mirror its depth map needs (see [Sources](#sources)).

Why this works: the back-side G-code needs its origin at the same physical point as the front side's. A flip about the stock's vertical or horizontal centre line maps the stock's footprint onto itself, so every G-code origin (any corner, or Center) lands back on the same point, and the back-side canvas has the same size. A 45° flip turns a W×H footprint into an H×W one, and only points on the flip line stay put — which is why the Diagonal flip line always passes through the G-code origin. The origin corner (or, for Center, the stock centre, which stays the centre of the transposed footprint) is then the same physical point on both sides, and the back-side canvas has Width and Height swapped.

---

##### Step / Operation / Process Region

The **Process Region** selector is the adaptive gating mechanism. It defines which areas of the depth map this step will process, based on what prior steps have already accomplished.

| Mode | What it processes |
|---|---|
| Full depth map | The entire depth map — no reference to prior steps. |
| Depth map change | Only regions where this step's depth map is deeper than that of the **reference step**: the most recent earlier step whose source visibility differs from this step's. Each depth map is composited from its own step's source visibility, so with steps A, A+B, A+B the second and third both process source B's region (both against the first step), and with A, A+B, A+B+C the third processes only C. The comparison tolerates 2 px sideways: a pixel counts only where this step's depth map is deeper than the reference step's deepest value within 2 px, so a sharp wall that two rasterizations of the same mesh place 1–2 px apart is no change, while thin new features keep their full depth. What any earlier step actually cut plays no part, so no step needs to be computed; where this step's depth map is shallower, nothing is processed. Offered only where a reference step exists (and on a step already set to it); without one it processes the full depth map. |
| Residual from prior step | Only regions where material remains that this step's depth map (built from this step's own source visibility) says should have been removed — areas where the prior step's result falls short of this step's target depth. A source hidden in the prior step but visible in this one counts entirely as residual; where the prior step cut deeper than this step's depth map (e.g. for a source hidden here), the residual is zero. |
| Inaccessible by prior tool | Only material that the prior tool's geometry could not remove (too narrow, wrong shape), regardless of the depth achieved. |
| Reachable residual | Intersection of "this tool can reach here" AND "the prior step left residual here." |
| Reachable inaccessible | Intersection of "this tool can reach here" AND "the prior tool could not reach here." |

Use the **Processing Mask** view (Ctrl+9), the **Prev Residual − Unaccessible** view (Ctrl+6) and, for "Depth map change", the **Depth Map Change** view (Ctrl+8) to verify the gating is configured as intended before computing.

**Z-threshold** — a depth threshold in mm. In "Full depth map" mode: only process pixels deeper than this value. In all other modes: only process regions where the residual (or inaccessible depth, or depth map difference) exceeds this value, skipping areas that deviate from the reference by less than this amount.

**Z range** (Raster Scan and Scallop) — shown below Z-threshold, since it too limits which part of the depth map the step cuts; see [Raster Scan](#step--operation--raster-scan).

Cutout's **Split level** and Pocket's **Target depth** are the same underlying field, relabeled, but no longer share one convention: Split level keeps the "0 = auto, split at the depth-map midpoint" behaviour (no Auto checkbox — it's shown only for the Pocket family), while Target depth treats 0 literally (a full-stock flattening pass at Z=0) and exposes its own **Auto** checkbox for the old "track the depth map's deepest point" behaviour instead; see their own sections above.

---

##### Step / Operation / Path Optimization

**Optimize path order (2-opt)** — reorders path segments using a 2-opt TSP solver to reduce total rapid travel distance between segments. Not shown for [Contour](#step--operation--contour), whose rings are ordered along the contour graph instead (see [Contour Pipeline](#contour-pipeline)), for [Scallop](#step--operation--scallop), which cuts each ring after the one it is measured from, nor for Pocket and Level Clearing (below). Greyed out and has no effect when **Cut direction** is set to Climb or Conventional, since a locked direction cannot be reordered — see [Climb / conventional cut direction](#climb--conventional-cut-direction). [Pocket](#step--operation--pocket) and [Level Clearing](#step--operation--level-clearing) scan directions use their own dedicated ordering (along each region's level graph for Onion Skin, region-sequential for Zig-Zag — see [Pocket Pipeline](#pocket-pipeline)).

**Avoid cutting air** — removes the parts of every pass where the tool would only feed through air, because an earlier step has already removed the material there, or because the move stays at the stock surface (Z=0) where there's nothing to cut. Applies to every algorithm and to every pass, including the final pass and single-pass steps: a refining step's finishing pass over an area the previous step already cut to depth is skipped as well. An air run at the start or end of a segment is always trimmed; an air run in the middle of a segment is removed (splitting it in two) only if it's long enough that the extra retract and plunge take less time than feeding straight through — the same break-even rule as Contour's Lateral tolerance, using Safe height and Rapid feed from Settings. The step's result map is unchanged. Off by default. See [Air-cut pruning](#air-cut-pruning).

---

#### Step / Tool

| Parameter | Description |
|---|---|
| Library | The [Tool Library](#tool-library) tool this step uses, or (none). Lists only tools whose profile the step's algorithm accepts. Choosing a tool copies its profile, diameter, V-bit angle, custom profile curve, undercut geometry (neck, shank, head) and — for the project's Material — feed rate, plunge rate, spindle speed and step-down into the step's fields, and links the step to the tool. The fields stay editable. A status next to the field shows when the step no longer matches the library: **● modified** (cutting data differs), **● geometry differs** (profile, diameter, V-bit angle, custom profile curve or undercut geometry differs — e.g. after switching to an algorithm that forces another profile), **● no data for *material*** (the tool has no cutting data for the project's Material; only the geometry was copied) or **● not in library** (the tool was deleted; the step keeps its values). The **⋯** button offers Re-apply from library, Update library tool from this step (writes the step's cutting data for the project's Material into the tool; never its geometry), Save as new library tool…, Unlink and Open Tool Library…. |
| Profile | Cutter shape: Ball (hemispherical tip), End Mill (flat tip), V-Bit (angled V), Custom (any rotationally symmetric edge drawn in the [Tool Library](#custom-profiles)). Cutout and Registration Holes restrict this to End Mill only, and V-Carving (Hybrid) to V-Bit only; the other V-Carving modes accept V-Bit, Ball and Custom. The undercut cutters are offered only for [Undercut](#step--operation--undercut), which accepts nothing else: **Lollipop** (a sphere on a neck), **T-Slot** (a flat disc on a neck) and **Dovetail** (a disc with an angled top flank on a neck). A Custom curve is drawn and edited only in the Tool Library; choosing the tool in Library copies it into the step (use Re-apply from library after editing it). The step keeps its own copy of the curve, so a project still computes with the tool missing from the library. A Custom step with no curve can't be computed; choose a Custom tool from the Library first. |
| Diameter | Cutter diameter in mm. With a Custom profile it comes from the curve and can't be edited. For an undercut cutter, the head's (widest) diameter. |
| V-bit angle | Included angle of the V-bit in degrees. Shown only when V-Bit is selected. |
| Neck diameter | Undercut cutters only: diameter of the neck directly above the head, in mm. Must be smaller than the head diameter. The difference sets how far the tool reaches sideways under an overhang (half of it). |
| Neck length | Undercut cutters only: distance from the tip to where a wider shank starts, in mm. Only matters when Shank diameter is larger than Neck diameter: the shank must stay above all material, so the tool can't cut deeper than this below the stock top. |
| Shank diameter | Undercut cutters only: diameter of the shank above the neck, in mm. 0 (or anything not larger than Neck diameter) means the neck runs all the way up. |
| Head height | T-Slot and Dovetail only: thickness of the head (the disc), in mm. |
| Dovetail angle | Dovetail only: angle between the head's sloped top flank and its flat bottom face, in degrees. The flank narrows the head from Diameter at the bottom to the top of the head; the head must still be at least as wide as the neck there. |
| Extra offset | Stock-to-leave allowance (mm), applied both laterally (x/y) and vertically (z). The step deliberately stops this far short of the target depth map, so a following step (typically the same tool with Extra offset = 0) can refine the result. 0 = none. Not shown for Cutout or Pocket, which each have their own separate Boundary offset field instead — see [Step / Operation / Cutout](#step--operation--cutout) and [Step / Operation / Pocket](#step--operation--pocket). |
| Feed rate | Cutting feed rate in mm/min. |
| Plunge rate | Feed rate in mm/min for vertical descents: plunges, and pecks inside a cut (e.g. Registration Holes' pecked holes). Ramps run at the cutting feed scaled by the Ramp-in dress-up's Ramp feed rate (100 % by default), since they move mostly sideways. 0 = use Feed rate. |
| Spindle speed | Spindle speed in RPM. When > 0, the step's G-code starts the spindle with `M3 S…` (clockwise at this speed, which also changes the speed of a spindle already running) followed by the spin-up dwell from [Settings](#file-menu); consecutive exported steps at the same speed don't repeat it. 0 = no spindle command (the preamble's `M3` and speed apply). |

**Step-down controls (Raster Scan and V-Carving):**

| Parameter | Description |
|---|---|
| Max step-down | Maximum depth per roughing pass (mm). If the required depth exceeds this, multiple passes are generated automatically. |
| Final step-down | Depth of a separate finishing pass (mm). 0 means no finishing pass; the last roughing pass goes directly to full depth. |

V-Carving has its own independent pair of fields with the same labels and
meaning — changing Raster Scan's Max/Final step-down has no effect on a
V-Carving step, and vice versa.

Contour also shows a **Max step-down** field here, but with a different
meaning: it bounds how many redundant levels lateral pruning may collapse —
see [Contour lateral pruning](#contour-lateral-pruning) — and, with Adaptive
levels (CDF), the spacing of the levels. Contour's actual Z-level spacing is
otherwise the separate **Z increment** field under
[Step / Operation / Contour](#step--operation--contour), which Max step-down
doesn't limit.

Scallop cuts everything in one pass and only warns when that meets more
remaining material than **Max step-down**.

Level Clearing shows **Max step-down** as the largest allowed spacing of
its levels; their spacing itself is Z increment — see
[Step / Operation / Level Clearing](#step--operation--level-clearing).

Cutout shows its own independent Max/Final step-down pair too, alongside
its own Cut depth and Boundary offset fields — see
[Step / Operation / Cutout](#step--operation--cutout).

Registration Holes shows only **Max step-down**, as its helix pitch (Z drop
per revolution) or peck depth — see
[Step / Operation / Registration Holes](#step--operation--registration-holes).

Undercut shows no step-down field here. Its level spacing is the
**Level step-down** field under
[Step / Operation / Undercut](#step--operation--undercut).

---

#### Step / Dress-up

The **Dress-up…** button on each step's tab opens that step's tool path dress-up settings. Ramp-in, back-off, arc-rounding and adaptive feed are optional, off-by-default G-code refinements that only change how the tool travels between cuts, or how fast it cuts — the cut geometry itself is unaffected; see [G-code generation](#g-code-generation) for how they fit into path emission. Tabs is the exception: available only for Cutout steps, it changes the cut geometry itself, applied earlier in the Cutout pipeline rather than at G-code emission time — see [Cutout Pipeline](#cutout-pipeline). Dress-up settings are per-step: a newly added step inherits the settings of the step that was current when it was added, and different steps (e.g. a roughing pass vs. a finishing pass) can use different dress-up configurations.

Undercut steps don't use ramp-in or back-off: their checkboxes are greyed out and, if set, ignored. Both move the tool sideways along the cut while it rises, and under an overhang that could hit the part. Arc-rounding still applies, since it only rounds corners at safe height.

**Ramp-in** — replaces a straight vertical plunge with a zig-zag ramp for the portion of the descent that lies below the ramp start Z (by default the stock surface, z = 0) and within the max ramp depth of the plunge's target. Any travel above that remains a plain vertical plunge. The ramp retraces the upcoming cut path's own footprint — so it never cuts outside it — and never rises above the depth the final pass leaves at that position.

A path can start with a near-vertical plunge of its own (at least 75° steep), as a multi-pass path often does where a pass enters at the previous pass's level and drops straight to its own. The ramp then targets the bottom of that plunge rather than its top: the zig-zag runs along the path beyond the plunge down to the plunge's target depth, the tool moves back up to the plunge's start, and the path then runs unchanged, through what the zig-zag has already cleared. This also applies when the tool arrives at the path's start without a plunge, along a linking move. If the path beyond the plunge is too short to ramp along, the entry stays as it would be otherwise.

| Parameter | Description |
|---|---|
| Ramp angle | Target descent angle of the zig-zag, in degrees. |
| Max ramp length | How far ahead along the upcoming cut path the zig-zag is allowed to range, in mm. |
| Max ramp depth | Deepest descent, in mm, that one zig-zag covers: it begins at the lower of the ramp start Z and the plunge's target depth plus this value. 0 = no limit (the zig-zag always begins at the ramp start Z). For a near-vertical plunge at the start of the path, the zig-zag never begins below that plunge's start, so it covers the whole plunge even if that's deeper than this value. For a multi-pass path, set it to the step-down so that each pass's zig-zag begins at the level of the previous pass rather than retracing that already-cleared depth. The vertical plunge above it only runs through cleared material where an earlier pass reached the entry point at that depth; keep this value larger than the step-down, or at 0, if entry points differ between passes. |
| Ramp start Z | Height, in mm, at which the zig-zag begins; the tool plunges vertically only down to here. Default 0 (the stock surface). Set it to the highest point of the stock when the stock extends above z = 0 (e.g. uneven or oversized blanks), so the vertical plunge never enters material. Must be below the safe height. |
| Ramp feed rate | Feed rate of the zig-zag (and of the move back up after a ramp to a near-vertical plunge's bottom), in % of the cutting feed rate. Default 100. Lower it where the tool's end cuts poorly, so the descent loads it less than a sideways cut does. |

**Back off before retract** — before retracting to safe height, backs the tool away a short distance from the wall it just cut by retracing its own path backwards, to avoid rubbing or burning the surface while lifting. If the last move had too little lateral travel to cover the distance (e.g. a near-vertical raise), the back-off continues into the moves before it. It rises at 45° while backing off, but never drops below the surface the tool just cut — where the path came down more steeply than that, the back-off follows the path's own slope instead.

| Parameter | Description |
|---|---|
| Back-off distance | How far to back away before retracting, in mm. |

**Arc-round rapid corners** — rounds the two sharp 90° turns of a rapid move (retract → traverse → plunge) into tangent arcs, so the tool can carry speed through the corner instead of coming to a full stop twice. Both corners always share the same radius. Unlike the plain rapid it replaces, the arc is emitted as coordinated G1 motion (see [G-code generation](#g-code-generation)), so it needs its own literal feedrate rather than reusing the Rapid feed setting (which is time-estimate only and never appears in the G-code).

| Parameter | Description |
|---|---|
| Arc radius | Requested corner radius, in mm. Automatically reduced when there isn't enough room — e.g. a shallow cut, a short rapid, or a small safe height — and never exceeds the safe height (a global machine parameter, set under File → Settings), since a corner's lateral sweep is only safe above the stock surface. |
| Arc feed | Literal feedrate commanded on the arc's G1 moves, in mm/min. |

**Adaptive feed** — lowers the feed rate where a [simulation of the cut](#cutting-load-simulation) finds the tool loaded most: where the cutting load is above a limit, and before the tool runs into a wall, such as the dead end of a slot. The path stays the same. It applies to cuts, ramp-ins and back-offs, always in % of the cutting feed. A ramp-in runs at the lower of its own Ramp feed rate and the adaptive feed; the two reductions don't add up (a Ramp feed rate above 100 % is held to the cutting feed). Vertical plunges keep the plunge rate. Where both rules apply, the lower feed counts. See [Adaptive feed](#adaptive-feed) for how the feed is derived.

| Parameter | Description |
|---|---|
| Load limit | Highest cutting load at full feed, in % of a full tool-width slot, the unit of the [Cutting load](#view-menu) path colour. Above it, the feed falls so that load × feed stays at the limit. Default 75: a slot runs at 70 % feed, a 50 % stepover at full feed. In Level Clearing the load hardly exceeds 100, so a limit of 100 or more changes little. 0 = off. |
| Feed at wall hits | Feed where a cut runs into a wall (the dots of the [Wall contact](#view-menu) path colour), in % of the cutting feed. Default 40. 100 = off. |
| Slow-down distance | How far before a wall hit the reduced feed starts, in mm, plus the distance the machine needs for braking. Default 2. |

The defaults are starting values, not derived from a force calculation; test them on your machine. The simulation runs after computing the step, after changing the settings, or at export if it's still missing. The step's info line then shows the lowest feed, and a warning if it leaves less than 0.02 mm per tooth, where the edge rubs instead of cutting (only for a step linked to a library tool, with a spindle speed). If the simulation was cancelled or isn't possible, the info line says so and export asks before writing the step at full feed. Not available for Undercut steps.

**Tabs** — leaves short, uncut bridges around the perimeter of a Cutout step's closed cutting loop, so the finished part stays attached to the surrounding stock. Unlike the dress-ups above, tabs change the cut geometry itself rather than just how the tool travels between cuts — see [Cutout Pipeline](#cutout-pipeline). Available only for Cutout steps; greyed out (but still editable/persisted) for every other algorithm.

| Parameter | Description |
|---|---|
| Tab count | Number of tabs, evenly spaced around each closed loop's perimeter. A step whose silhouette has several disjoint shapes (e.g. separate letters) gives each shape its own full set of tabs. |
| Tab width | Each tab's footprint along the cut path, in mm. |
| Tab height | How much material each tab leaves uncut, in mm — within a tab, the tool stops this far short of full depth, however many passes that takes (see [Cutout Pipeline](#cutout-pipeline)). |
| Phase | Shifts every tab together, as a percentage of the spacing between two adjacent tabs. Useful for nudging a tab off an unwanted spot (e.g. a sharp corner). |
| Tab angle | Wall angle of the tab's taper, from horizontal, in degrees. 90° is a vertical, rectangular-walled tab (the tool steps straight up onto it); lower values taper the tab into a trapezoid instead, so the tool ramps onto and off it. |

Being a Z-only change, a tab doesn't alter the toolpath's outline, so it's otherwise invisible in the 2D preview. Each tab is instead marked there with a filled circle sized to its width, toggled together with cut moves and rapids — see [View Menu](#view-menu).

---

### Menus

#### File Menu

| Item | Shortcut | Description |
|---|---|---|
| New Project | Ctrl+N | Discard the current canvas, sources, steps, and parameters and restart from default values. |
| Open Project… | Ctrl+Shift+O | Reload a previously saved `.prj` file, restoring the canvas, every source's placement, and all step configuration. |
| Save Project | Ctrl+S | Save the current canvas, sources, and step configuration to the project's `.prj` file; for an untitled project, asks for a file name as Save Project As… does. |
| Save Project As… | Ctrl+Shift+S | Save the project to a new `.prj` file, which becomes the project's file for later saves. |
| Open Source… | Ctrl+O | Load a grayscale image or import an STL mesh as the canvas's base source, replacing the whole project (see below). |
| Export Toolpath… | — | Export G-code for selected computed steps to a `.nc` file. The file opens with comment lines naming the project file (or *Untitled (not saved)*) and the export's local date and time, followed by the preamble. The **Tool** list at the top checks exactly the computed steps that use the chosen tool (**All** checks every computed step); it shows the entry matching the current checkboxes. |
| Settings… | — | Configure machine parameters (see below). |
| Exit | Ctrl+Q | Quit the application. |

New Project, Open Project…, and Exit all check for unsaved changes first: if the current project differs from what was last saved (or loaded), you're prompted to save, discard, or cancel before continuing.

**Open Source…** opens a single file picker that accepts either an image (PNG, JPG, BMP, GIF, TIFF, WEBP) or an STL mesh; which one you pick decides what happens next. An image becomes the canvas's base source directly. An STL brings up an **Import STL** dialog first:

| Parameter | Description |
|---|---|
| Flip | Presets the three rotations below for turning the mesh over across one of the stock flip axes of the [Registration Holes](#step--operation--registration-holes) step, for importing the back side of a two-sided job: **None** (0°, 0°, 0°), **Vertical axis** (180° around Y), **Horizontal axis** (180° around X), **Diagonal (+45°)** (180° around X, then 90° around Z) or **Diagonal (−45°)** (180° around X, then 270° around Z). Choose the same axis as the Registration Holes step's Flip axis; for a Diagonal, the direction that step uses (+45° through a Bottom-Left/Top-Right origin, −45° through Top-Left/Bottom-Right). The preset shown follows the rotations: it reads **Custom** when they match none of the presets, and choosing Custom leaves them unchanged. |
| Rotate around X / Y / Z axis | Rotates the mesh by 0°, 90°, 180°, or 270° around each axis before rasterizing, applied in X → Y → Z order. A 90°/270° rotation around X or Y turns a *side* of the mesh into the top-down view, so a side profile can become the depth map, not just the mesh's native top or bottom face. |
| Set width/height/max depth from mesh bounding box | Shown only when this STL is establishing the canvas's base source. When checked (the default), populates the Canvas section's Width, Height, and Max cut depth from the rotated mesh's bounding box, assumed to be in millimeters — the common STL convention — and locks the aspect ratio. A live preview shows the resulting physical size as the rotation changes. |

No resolution is chosen in this dialog. The mesh's footprint follows from its bounding box in mm and the source's own Scale, which defaults to reproducing the mesh's true physical size; the mesh keeps its exact proportions there.

**STL sources are rasterized on the canvas grid.** An STL source carries two rasters. The first, rasterized on import at the canvas's current effective resolution, tiles the mesh's bounding box and serves only as the live preview while you edit the source's Offset, Rotation, Scale or Mirror: it is stretched onto the canvas with interpolation, which is fast but invents in-between heights wherever the surface jumps, and leaves the pixels along the outline only partly covered. Its pixel count has no effect on what is carved. The second is the mesh rasterized directly on the canvas grid at the source's current placement, so that every canvas pixel is one exact sample of the mesh, covered or not. It is built once a source is added, replaced or loaded, or the canvas changes, and again at **Compute Step** / **Compute All Steps** if the placement was edited since; every step is computed against it. It is kept until the placement, the canvas or the mesh changes, and isn't saved with the project.

Adding an STL as an additional source (via a source tab's **Add Source** button, rather than as the very first/base source) shows the same dialog without the Physical Size section, since a non-base source must never resize the canvas.

**File → Save Project** after an STL import stores the STL file's path together with its chosen rotation, instead of a bitmap reference. Reopening the project re-parses the STL and rasterizes it again with the same rotation and placement, so the result is reproduced exactly. If a source's file has since been moved or deleted, the project still loads with every other source and setting intact, and a warning explains that it must be re-added manually via **Open Source…** or a source tab's **Add Source** button.

**Settings dialog:**

| Parameter | Description |
|---|---|
| Safe height | Z height used for all rapid travel moves between cuts (mm). |
| Rapid feed | Feed rate for rapid moves, used only for time estimates (mm/min). |
| Max acceleration | Machine acceleration, used only for time estimates (mm/s²). |
| Spindle spin-up dwell | Pause in seconds emitted as `G4 P…` after each step's `M3 S…` spindle start, so the spindle reaches its new speed before cutting. 0 = no pause. `G4 P` is in seconds on GRBL and LinuxCNC; some controllers read it as milliseconds — check yours. |
| Max spindle speed | Highest speed your spindle runs, in RPM. The Tool Library's [cutting recommendations](#cutting-recommendations) never suggest a faster spindle speed. 0 = no limit. |
| Min spindle speed | Lowest speed your spindle runs reliably, in RPM; below it a router spindle has little torque. [Cutting recommendations](#cutting-recommendations) never suggest a slower spindle speed. 0 = no limit. |
| Max feed rate | Highest cutting feed your machine moves at, in mm/min. [Cutting recommendations](#cutting-recommendations) never suggest a faster feed. 0 = no limit. |
| Tool deflection | How far the tool may bend sideways, in mm (default 0.1). Used only by the [Wall contact](#cutting-load-simulation) path colour: material within this distance of the tool counts as contact. |
| G-code Preamble | G-code inserted before the cutting program (spindle start, dwell, etc.). |
| G-code Postamble | G-code inserted after cutting (spindle stop, return to home, etc.). |

These settings are saved with the project, and opening a project restores them. **Save as Default** saves the dialog's current values as the user-wide defaults, which apply at startup and to every **New Project**. They're stored in `%APPDATA%\bm2gcode\machine_defaults.json` on Windows and in `~/.config/bm2gcode/machine_defaults.json` elsewhere. **Use Defaults** loads the saved defaults into the dialog, for example to update an older project; they take effect when you click OK. Until defaults are saved, the built-in values are used. If the file can't be read, it is renamed to `machine_defaults.json.bak`, a warning is shown, and the built-in values are used instead. A project file that lacks a setting gets it from the defaults.

Tool path dress-ups (ramp-in, back-off, arc-rounding, adaptive feed) are configured per step instead, via the **Dress-up…** button on each step's tab — see [Step / Dress-up](#step--dress-up) above.

---

#### Steps Menu

| Item | Shortcut | Description |
|---|---|---|
| Add Step Before Current Step | | Insert a new step before the currently active step tab, with a copy of its settings. |
| Add Step After Current Step | | Insert a new step after the currently active step tab, with a copy of its settings (same as the tab's **Add step** button). |
| Duplicate Current Step | | Append a copy of the currently active step — all its settings, dress-ups and source visibility — after the last step. The copy starts uncomputed. |
| Remove Current Step… | | Remove the currently active step after confirmation (same as the tab's **Remove this step** button). Disabled while only one step exists. |
| Compute Current Step | F5 | Compute the toolpath for the currently active step tab. If the step's cuts read the previous step's toolpath (a Process Region other than Full depth map or Depth map change, or Contour's or Scallop's Avoid cutting air) and an earlier step is outdated or not computed, it asks whether to recompute those steps first. **No** computes this step against the results as they are. |
| Compute All Steps | F6 | Compute, in sequence, every step whose result is outdated or not computed. Steps that are up to date are skipped. |

**Outdated steps.** Every step's result map builds on the previous step's (it is what the 3D preview shows, and what the next step's Process Region and Avoid cutting air read). So a step's toolpath depends on its own inputs, and its result also depends on every earlier step. A step's own inputs are its parameters, feeds and linked tool included (stats and export use the values it was computed with), its depth map (the canvas settings and the placement, blend and content of each source it sees), and the machine settings Z safe and rapid feed. The step's info line in the **Results** section below the steps marks a computed step:

- **⚠ Outdated**: its toolpath and G-code no longer match the settings. The line gives the reason:
  - *inputs changed*: its own inputs changed.
  - *Step k changed*: its cuts read the previous step, and that step was recomputed, removed or inserted since. Recomputing this step makes it current.
  - *earlier step outdated*: its cuts read the previous step, whose result is outdated (marked ⚠ Outdated or ⓘ Preview outdated), so recomputing this step alone keeps it outdated. Recompute from the first outdated step (Compute All Steps does that).
- **ⓘ Preview outdated**: its toolpath is current, but an earlier step changed, so its result map (the preview, and the next step's input) is not.

Changing a value back makes the step current again. Ramp-in, back-off and arc-rounded corners only affect G-code emission and never make a step outdated; Cutout tabs change the cut and do. **Export Toolpath…** marks outdated steps in its list and, before exporting them, asks with each one's reason.

---

#### Tools Menu

| Item | Shortcut | Description |
|---|---|---|
| Tool Library… | Ctrl+T | Open the [Tool Library](#tool-library) editor. |

##### Tool Library

The tool library is a list of cutting tools shared by all projects. It lives in one file outside any project: `%APPDATA%\bm2gcode\tool_library.json` on Windows, `~/.config/bm2gcode/tool_library.json` elsewhere. On first run it is created with a 6 mm end mill, a 3 mm ball nose and a 60° V-bit, with cutting data for Softwood, Hardwood and MDF. If the file can't be read, it is renamed to `tool_library.json.bak`, a warning is shown, and the starter library is used instead.

Each tool has a name, tool number, profile, diameter, number of flutes, V-bit angle, custom profile curve, flute length, shank diameter, overall length, rated maximum spindle speed and notes, plus cutting data per material: feed rate, plunge rate, spindle speed and max step-down. A shank diameter of 0 means the shank is as wide as the cutter; an overall length of 0 means it isn't specified, and a maximum spindle speed of 0 means the tool sets no limit. Undercut cutters (Lollipop, T-Slot, Dovetail) also have a neck diameter, neck length, head height and dovetail angle, each editable only for the profiles that use it; for them, a shank diameter of 0 (or one no wider than the neck) means the neck runs all the way up, and these fields together with the shank diameter are copied into Undercut steps and shape their toolpaths. Otherwise, shank diameter and overall length only describe the tool and shape its preview, and the number of flutes and the maximum spindle speed are used only for [cutting recommendations](#cutting-recommendations); none of these is copied into steps or affects toolpaths. Stepover isn't part of the library — it describes the finish a step wants, so it stays a step setting.

The editor's **Tools** tab lists the tools (New, Duplicate, Delete), shows the selected tool's geometry with a side-view preview of the whole tool (cutting part and shank, drawn to scale; the cutting part is the flute length measured from the tip, never shorter than the V-bit's cone or the ball, and the tip plus one radius (at least one diameter) when no flute length is set; without an overall length only a stub of the shank is drawn, open at the top), and its cutting data per material. Selecting a row, or picking a material in the **Material** box, shows that material's values in the fields below; a material the tool has no data for yet gets a row with the values the fields show. A value is stored when Enter is pressed or the field loses focus, as in the side panel. The fields are greyed out while no material is selected. **Remove** deletes the selected material's row; **Recommend…** computes cutting data for the selected material (see below). For a Custom profile, **Edit profile…** opens the profile editor (see below). The **Materials** tab adds, renames and deletes materials; deleting one that tools have cutting data for asks first and removes that data too. It also holds each material's reference data for cutting recommendations: cutting speed vc, step-down per pass as a multiple of the cutter diameter, and the feed per tooth fz for cutter diameters of 1, 2, 3, 4, 5, 6, 8, 10 and 12 mm. **Load preset** fills them from one of nine materials (cast and wrought aluminium, soft and hard plastic, hardwood, softwood, MDF, brass/copper/bronze, steel); the values can then be edited. **Import…** merges another library file (tools already present by id can be replaced, kept alongside, or skipped); **Export…** writes the library to a file. **OK** saves the library; **Cancel** discards the changes.

##### Cutting recommendations

**Recommend…** on the Tools tab computes feed rate, plunge rate, spindle speed and step-down for the shown tool in the chosen material, using the method and table of Stepcraft's milling-parameter sheet ("Fräsparameter"), which the material presets come from:

- Feed per tooth fz: the material's value for the tool's diameter, interpolated linearly between the table's diameters. Below 1 mm or above 12 mm the nearest end value is used, with a note: chip load grows little beyond about 12 mm, so extrapolating would overstate it for large cutters such as surfacing bits. A custom feed per tooth entered in the dialog replaces the table value, for example from the cutter manufacturer's chip-load chart.
- Spindle speed n = vc · 1000 / (π · d), rounded to 100 RPM and kept between the [Min and Max spindle speed](#file-menu) and below the tool's rated maximum speed, with a note when a limit applies. If the spindle's minimum exceeds the tool's rated maximum, a warning says the tool can't be run safely on this spindle.
- Feed rate vf = n · z · fz, with z the tool's number of flutes.
- When vf exceeds the [Max feed rate](#file-menu), the feed per tooth is kept and the spindle slows down instead: n = max feed / (z · fz), rounded down to 100 RPM. A lower cutting speed is harmless for carbide cutters in wood, plastics and non-ferrous metals. A thinner chip, though, makes the edge rub instead of cut, which heats and dulls it and burns wood or melts plastic. Only when that n would fall below the Min spindle speed is the spindle held at its minimum and the feed set to the maximum. The feed per tooth then drops, and a warning gives the reduction and suggests a cutter with fewer flutes. The dialog shows the effective vc and fz that result.
- Plunge rate = vf / 3.
- Step-down = the material's step-down factor · d, but at most the flute length when one is set. For cutters larger than 12 mm, d = 12 mm is used, with a note, so a 2" surfacing bit isn't asked to take 25 mm per pass in wood. The presets use the sheet's slot depths for its most conservative cutter series: 0.05 · d for metals, 0.5 · d for wood and plastics.

The dialog shows each intermediate value: the inputs and the calculated spindle speed first, then the results (spindle speed and feed rate highlighted, then plunge rate and step-down), and last the effective cutting speed and feed per tooth that the results give. An **Adjustment** scales vc for this calculation: Roughing −25 % or Finishing +25 %, as the sheet suggests. The spindle speed range, max feed rate and a custom feed per tooth (0 = the material's table) can also be set for this calculation only. For V-bits and Custom profiles the full diameter is used, so a note points out that the cutting diameter near the tip is smaller. **Use values** stores them as the tool's cutting data for the material.

##### Custom profiles

A Custom profile describes a cutter none of the built-in shapes covers, for example a point-cutting round-over bit, whose edge rises from a sharp tip in a concave arc to the full diameter. You draw the right half of the cutter's side silhouette: r is the distance from the spindle axis, z the height above the tip, both in mm. The curve is a chain of cubic Bezier segments. Each point has two handles that set the direction and tension of the curve through it. The first point always lies on the axis.

Choosing Custom for a library tool starts from a point round-over as wide as the tool's diameter. **Edit profile…** opens the editor:

- **Start from preset** replaces the curve with a Point round-over (diameter, height, tip angle; a 0° tip with height = radius is a concave quarter circle), Ball, V-Bit, Flat or Bull nose (flat bottom with a rounded corner), which you can then adjust.
- Drag a point to move it together with its handles, or drag a handle to reshape the curve. With **Smooth** on, the opposite handle follows to keep the curve's tangent continuous; hold Shift while dragging a handle to break it into a sharp corner. **Selected point** shows the point's r and z for exact entry from a datasheet.
- Double-click the curve or press **Add point** to insert a point without changing the shape; Delete or **Delete point** removes the selected point. Ctrl+Z undoes.
- The mouse wheel zooms, right- or middle-drag pans, **Fit** frames the curve, and **Snap to grid** rounds positions to the grid spacing shown in the corner.

The canvas shows the drawn curve (white) and its mirror image (grey), with the shape the toolpaths will use filled behind them and outlined in dashed orange. That shape is the curve's *lower envelope*: at each radius, the lowest point the edge reaches, measured from the lowest point of the whole edge (where Z = 0 is touched off). A 3-axis cutter only meets material from above, so parts of the curve that turn back toward the axis (undercuts) are hidden behind a lower part at the same radius and have no effect. The editor warns about them, and about an edge whose lowest point isn't on the axis. The tool's diameter is twice the largest radius of the curve.

Projects stay self-contained: a step copies the library values into its own fields and only remembers which tool (and material) they came from, so a project opens with the same values on a machine whose library lacks that tool. Editing the library doesn't change any step by itself — linked steps show **● modified** until re-applied. Library edits don't mark the project as changed; linking, unlinking or re-applying does.

Each library value is written to all three step-down fields (Raster Scan / Pocket / Contour / Scallop / Registration Holes, V-Carving, Cutout), so switching the step's algorithm later doesn't leave a stale value; the status only compares the field the current algorithm uses. An Undercut step's Level step-down isn't a step-down field in this sense: the library never writes it and the status doesn't compare it, and updating the library tool from an Undercut step keeps the tool's step-down for the material.

---

#### View Menu

All visualization modes show data for the currently active step. Cut moves, rapid moves, tab markers, and registration hole outlines can be toggled in any mode with **C**, **R**, **T**, and **H**. When ramp-in, back-off, or arc-rounding dress-ups are enabled for a step (see [Step / Dress-up](#step--dress-up), above), the 3D toolpath preview (mode 0) renders them too, toggled together with rapid moves. Tabs are different: they're baked into the cut geometry itself, so they always show up as real Z-height changes in the 3D preview regardless of any toggle. The **T** toggle instead controls a 2D-only marker — a filled circle at each tab, sized to its width — since a top-down view has no other way to show a Z-only feature. The **H** toggle (**Show registration holes**) draws every Registration Holes step's hole outlines and flip axis in the 2D modes, from the step's current settings, so the placement can be checked before computing — see [Step / Operation / Registration Holes](#step--operation--registration-holes).

The 2D modes draw at the screen's own resolution, whatever the canvas size: zoomed out, each drawn pixel is the mean of a block of canvas pixels (an overhang is shown wherever any pixel of its block has one), and only the part of the canvas around the visible area is drawn. After zooming, panning or resizing, the view is redrawn at the new resolution once the movement pauses, so zooming in shows full detail and a pan past the drawn area fills in. The coordinate readout always reads the canvas pixel under the cursor.

**Show shading** (**S**) renders any of the 2D modes below as a hillshaded relief — simulated raking light and shadow over the mode's own colours — instead of a flat colour ramp, with vertical exaggeration auto-scaled from the max cut depth vs. the canvas footprint so shallow relief remains visible. The light falls on the drawn pixels, so the shading's detail follows the zoom. It has no effect in Step Path (3D) mode.

**Show overhangs** (**U**) shades, in the Original and Step Result modes, every pixel where a visible STL source has air below its top surface (see [Step / Operation / Undercut](#step--operation--undercut)). Image sources have no overhangs. It shows the air an Undercut step cuts: air narrower than the displayed step's Min. overhang width is left out, by the rule of its Open undercuts mode (2 px and Cut when the displayed step isn't an Undercut step). Pixels are coloured by the kind of air below them:

- **Magenta** — enclosed: the source's own solid lies below the air, above Max cut depth. Only an Undercut step can cut it.
- **Amber** — open below: every gap reaches Max cut depth, the stock's bottom face, as under a model scaled to float above full depth. It can be machined from the back after turning the stock over.
- **Blue** — reached: the part of either kind that the computed Undercut steps up to the displayed step reach. It is a top-down outline: the head radius around every position where the tool fits under an overhang at some level, so a blue pixel may still hold uncut air at another depth.

The first time the overlay is shown for an STL source, its mesh is read for the surface crossings, which can take a moment for a large mesh.

**3D path colour** (**L** steps through the choices) sets what the colour of the feed moves means in Step Path (3D):

- **Plain** — the kind of move (cut, plunge, ramp-in, back-off).
- **Cutting load** — how much material the tool removes per mm of travel, in % of a full tool-width slot at the step's step-down (for Level Clearing, its largest level spacing; without a step-down, the deepest cut found, which the colour bar names). A 50 % stepover reads about 50 %; corners, first passes and narrowing regions read higher. Ramps and plunges count at their own feed.
- **Wall contact** — how much of the material standing around it the tool would touch if it bent sideways by the Tool deflection set in [Settings](#file-menu), in mm³. It is steady along a wall, grows with the wall's height, and peaks where the tool runs into the end of a slot, which Cutting load doesn't show. A dot marks where a cut runs into a wall, such as a slot end or a tight inside corner, at any depth: contact at least doubles within 1 mm of path, then halves again within 3 mm or the cut ends. It must also reach three times the contact of a straight wall of the same height, and at least that of a straight wall one step-down high, so following a wall gives no dots.

- **Feed rate** — the feed in mm/min that the G-code runs at: the cutting feed, the ramp feed and the plunge rate, lowered by the step's [Adaptive feed](#step--dress-up) if that's on. With Adaptive feed on, it has the same dots as Wall contact; with it off, no simulation is needed, so it also works for Undercut steps. Cutting load and Wall contact always show the path at its programmed feeds.

The first time a step is shown in one of the simulated colourings, its path is simulated; the title then gives the highest values, or the lowest feeds. Show cut moves, Show rapids and the From/To scales apply as usual. The simulated colourings aren't available for Undercut steps, or while an earlier step has been recomputed since. The colours themselves don't change the G-code. See [Cutting load simulation](#cutting-load-simulation).

**Theme** switches the window between **Dark** (the default) and **Light**. The choice is a user-wide preference, kept in `appearance.json` next to the tool library. It needs the optional `sv-ttk` package; without it the menu is disabled and the light `clam` theme is used. The view itself keeps its dark background in either theme.

| Mode | Hotkey | Shows |
|---|---|---|
| Step Path (3D) | Ctrl+0 | 3D visualization of the computed toolpath. |
| Original | Ctrl+1 | The composited depth map for the current step — every source it can see, blended together — with stock margin if configured. |
| Step Accessible | Ctrl+2 | The deepest surface the current tool profile can reach — the depth map opened by the tool shape — shown in the same grayscale as Step Result. Step Unaccessible is the original minus this surface. Requires toolpath to be computed, and recomputation when tool parameters are changed.|
| Step Result | Ctrl+3 | The simulated surface that remains after this step — the depth achieved, pixel by pixel. For a Cutout step whose Cut depth exceeds Max cut depth (or a Registration Holes step whose Hole depth does), pixels actually cut all the way through render as a distinct highlighted colour instead of the ordinary depth grayscale, since a through-cut clips to the same value as reaching full relief depth — see [Cutout Pipeline](#cutout-pipeline). Requires toolpath to be computed.|
| Step Residual | Ctrl+4 | Material that this step failed to remove. Positive (warm) values indicate regions where the target depth was not reached; cf. the "Residual from prior step" option for "Process region". Requires toolpath to be computed.|
| Step Unaccessible | Ctrl+5 | Material that the current tool profile cannot remove. Positive (warm) values indicate regions where the target depth cannot be reached, regardless of strategy; cf. the "Inaccessible by prior tool" option for "Process region". Requires toolpath to be computed, and recomputation when tool parameters are changed.|
| Prev Residual − Unaccessible | Ctrl+6 | Difference between the prior step's residual and the current tool's inaccessible material. Positive (warm) values indicate residual material from the previous step that can be removed by the present tool; cf. the "Reachable residual" option for "Process region". Requires toolpath to be computed, and recomputation when tool parameters are changed.|
| Prev Unaccessible − Unaccessible | Ctrl+7 | Difference between the prior step's inaccessible material and the current tool's inaccessible material. Positive (warm) values indicate regions the current tool can reach that the prior tool could not; negative (cool) values indicate the current tool is more restricted than its predecessor; cf. the "Reachable inaccessible" option for "Process region". Requires toolpath to be computed, and recomputation when tool parameters are changed.|
| Depth Map Change | Ctrl+8 | Difference between this step's depth map and that of its reference step (the most recent earlier step whose source visibility differs; see the "Depth map change" option for "Process region"), each composited from its own step's source visibility; the title names both steps. With the same 2 px sideways tolerance as that option, positive (warm) values indicate where this step's depth map is deeper than the reference step's deepest value within 2 px — what that option processes; negative (cool) values indicate where it is shallower than the reference step's shallowest value within 2 px, which that option leaves alone. Available where a reference step exists; needs no computed step.|
| Processing Mask | Ctrl+9 | Binary mask of which regions will be cut in this step, based on the Process Region setting. Live update when Z-threshold is changed. "Reachable residual" and "Reachable inaccessible" depend on what this step's own tool can reach, so with these the view asks for the step to be computed first.|

**Canvas navigation:**
- All modes: scroll to zoom, middle-click drag to pan, double-click to reset.
- 3D mode: drag to rotate, Shift+drag to pan, scroll to zoom.

---

## Examples

*(To be added — each example will include an image, recommended step configuration, and annotated parameter settings.)*

Planned examples:
- Simple single-pass raster carving (coin / medallion)
- Two-pass: rough ball-nose mill + V-bit detail finish
- Letter/logo carving with V-Carving (Feature Width)
- Deep relief with contour roughing + raster finish

---

## Technical Details

This section describes how each algorithm works internally — the pipeline stages that transform the depth map into a toolpath.

### Core Concepts

**Depth map.** Each source is converted to a float32 grayscale array and resampled onto the canvas's pixel grid according to its Offset, Rotation, and Scale. The visible sources for a given step (see [Per-step source visibility](#per-step-source-visibility)) are then composited bottom-to-top — using each source's Blend mode, Opacity, and Depth range remap — into a single depth map for that step, where each pixel value is the desired cut depth as a fraction of Max cut depth (0 = surface, 1 = full depth). The z=0 colour setting controls overall polarity; canvas pixels not covered by any source get the Background depth.

**Canvas resolution.** The canvas's pixel grid density is chosen automatically between the Min. px/mm floor and the Max Megapixels ceiling (Canvas section): with no image source present it's exactly the floor; with one or more image sources present, it's the finest of their own native px/mm (each image's native pixel count relative to the physical footprint its Scale gives it), still bounded by the floor and ceiling. It is re-evaluated whenever the depth map is rebuilt, including while an image source's Scale is edited. STL sources don't influence it: each is rasterized on whatever grid the canvas has (see [Import STL](#import-stl)).

**Tool accessibility (morphological opening).** Before path planning, bm2gcode computes where the tool can physically reach. Grey-erosion of the depth map with a tool-shaped kernel gives the maximum depth achievable with the tool centred at each pixel. A subsequent grey-dilation recovers the reachable depth at each material point — because the tool can be centred nearby rather than directly above. Together these form a morphological opening and are the basis for all gating modes. The kernel shape depends on the tool profile:

- *Ball*: spherical cap offsets — `(R − √(R² − r²)) / max_depth`
- *V-Bit*: cone slope — `r / (tan(half-angle) × max_depth)`
- *End Mill*: zero inside the radius, infinity outside
- *Custom*: the profile's lower envelope h(r) (see [Custom profiles](#custom-profiles)) — `h(r) / max_depth` inside the radius, infinity outside. Extra offset grows it outward by a flat ring at the tip, the same lateral inflation the built-in shapes get from a larger diameter. In V-Carving's Feature Width mode, a feature of half-width w is carved to the lowest edge height at or beyond w, which for an edge that only rises outward is simply h(w).

The erosion and dilation (`grey_morphology.py`) give the same results as `scipy.ndimage.grey_erosion`/`grey_dilation`, but split the kernel into its rows: each row is a 1-row scipy filter, shifted by the row's offset, and the results are combined with a running minimum (erosion) or maximum (dilation). scipy's own 2-D filter precomputes an offset table whose size grows with the 4th power of the kernel radius (about 25 GB for a 25 mm tool at 10 px/mm); row by row, memory stays at a few image-sized arrays whatever the tool size. Flat kernel rows (End Mill) use a 1-D minimum filter whose cost doesn't depend on the row width, so End Mill kernels are much faster than Ball, V-Bit or Custom ones, whose cost still grows with the kernel area. Rows of output are computed in parallel tiles on all CPU cores. When `numba` is installed, kernels that aren't flat (Ball, V-Bit, Custom, and the Undercut tools' profiles) go to a compiled kernel instead: one parallel pass that takes the minimum over the kernel offsets, vectorised, with the same results as scipy. It visits the offsets deepest-reaching first and stops for each block of 16 output pixels as soon as no remaining offset can lower it, judged from the lowest input value in the block's window; V-Bit kernels typically need only a quarter of their offsets this way, Ball kernels most of them. Undercut's per-band erosions run in one such pass. `scipy.ndimage.binary_erosion`/`binary_dilation` build the same offset table, so masks use `grey_morphology.py`'s `binary_erosion`/`binary_dilation` instead: the flat grey operations on a copy of the mask padded with False, which gives scipy's results, including its treatment of everything outside the image as False. These are the Raster Scan Process Region gate, the Cutout silhouette, the Pocket boundary offset and the Onion Skin rings.

**Accessibility caching.** The grey-erosion/grey-dilation pair above is the most expensive part of computing a step, and it depends only on the tool geometry (including a Custom profile's curve), Max cut depth, and the work area's physical dimensions — not on step-down, threshold, gating mode, or any other per-step parameter. bm2gcode keeps a cache of these accessibility maps keyed by that combination, so recomputing a step after tweaking an unrelated parameter, or computing a later step with the same tool, reuses the previously computed result instead of rerunning the erosion/dilation. The cache is cleared whenever a source, the canvas, or the project changes.

**Result map.** After each step is computed, a float32 *result map* records how deep the material has been cut at every pixel. This is passed to the next step as the prior reference, enabling the Residual and Reachable gating modes: the residual is the next step's own depth map minus this result map, clipped at zero, so the prior step's depth map plays no part.

---

### Raster Scan Pipeline

1. **Kernel construction** — Tool geometry is discretised into a depth-offset kernel and a boolean footprint disk.
2. **Accessibility map** — Grey-erosion → grey-dilation (morphological opening) yields the reachable depth at each material point.
3. **Pass planning** — Max step-down and Final step-down define an ordered sequence of depth ceilings (e.g. 0.5 mm → 1.0 mm → 1.5 mm → 1.8 mm (final)). With a Z range, the achievable depth surface is first capped at its max (a copy; the cached surface stays uncapped), the ceilings start one step-down below its min instead of below the stock surface and end at its max, and the tool-centre pixels no deeper than min are masked out of the work region (not widened by the tool footprint like the Process Region gate, so spans start and end where the tool tip crosses min).
4. **Scan line / spiral extraction** —
   - *Horizontal/Vertical/Diagonal*: for each raster line at the step-over interval (perpendicular to the scan angle), contiguous spans of the gated work region are extracted by edge-detection on the binary mask. Each span becomes a full-depth segment. Diagonal (45°/135°) lines are sampled the same way along the tilted line — pixel positions where row+col (45°) or row-col (135°) is constant — at roughly √2 px point spacing instead of Horizontal/Vertical's 1 px. If Cut direction is Climb or Conventional, spans are reversed as needed so every line travels the same physical direction.
   - *Coil*: the work area is divided into a grid of rows and columns, stepped over independently on each axis, then traced as one continuous perimeter walk — clockwise or counter-clockwise depending on Cut direction — and split into straight legs (see [Coil raster pattern](#coil-raster-pattern)). Each leg's contiguous spans of the gated work region are then extracted the same way as a raster line.
   - *Spiral*: the work area is traced as one continuous curve — one closed ring around its edge, then a spiral inward whose rings morph from the rectangle into circles/stadiums at the centre (see [Spiral raster pattern](#spiral-raster-pattern)) — sampled about one pixel apart. The curve's contiguous spans of the gated work region are extracted the same way, gating each sample at its nearest pixel; Z is interpolated bilinearly from the achievable depth surface, the same linear interpolation a move between two neighbouring raster samples makes.

   See [Climb / conventional cut direction](#climb--conventional-cut-direction) for what Climb/Conventional/Either mean for each scan direction.
5. **Depth-slicing (multi-pass)** — Full-depth segments are split into per-pass sub-segments. Roughing passes skip pixels already at target depth or shallower than the final step-down reserve. The final pass covers all remaining pixels. Segments are broken wherever the gate changes. If Avoid cutting air is on, each pass's air-cutting runs are then removed (see [Air-cut pruning](#air-cut-pruning)), before ordering, so ordering and linking handle the resulting fragments like any other gated segments.
6. **Path ordering** — Greedy nearest-endpoint ordering, optionally refined by 2-opt TSP (see [2-opt TSP path reordering](#2-opt-tsp-path-reordering)). A locked Cut direction instead uses a line-adjacency-preserving oscillating sweep for Horizontal/Vertical (see [Climb / conventional cut direction](#climb--conventional-cut-direction)); 2-opt is skipped in that case. For Coil and Spiral, ordering is skipped entirely whenever the pass is still a single unbroken coil — locked or not, since there is no travel left to optimise — and falls back to ordinary greedy/2-opt reordering only once depth-slicing or masking has fragmented it into disconnected pieces.
7. **Terrain linking** — Short gaps between segments are bridged by a geodesic path along the roughing surface rather than a full retract (see [Geodesic terrain linking](#geodesic-terrain-linking)). Longer gaps use retract → rapid → plunge.
8. **Simplification** — Ramer-Douglas-Peucker reduces point count to within pixel resolution (see [Ramer-Douglas-Peucker simplification](#ramer-douglas-peucker-simplification)).
9. **Result simulation** — The toolpath is resampled at sub-pixel spacing, plus every segment's last point (so a line running down to the canvas edge counts as cut to its full end depth), and swept through a grey-dilation to compute the material state (result map) for subsequent steps.

---

### Level Clearing Pipeline

Level Clearing runs Pocket's infill at a series of levels. It shares Contour's achievable-depth surface and level planning, and Pocket's per-region infill, ordering and linking.

1. **Kernel + tool-centre surface** — The same planning-kernel grey erosion as Contour (cached under the same key, so a Contour step with the same tool reuses it), lowered by Extra offset.
2. **Level planning** — The band is the Z range with its max raised to the deepest point of the tool-centre surface, so that point is always the deepest level. Uniform levels are min + i·Z increment, the last one at the band's bottom. With Adaptive, each level but the deepest moves to the flat floor with the most flat pixels within its own depth range: from halfway to the level above (min, for the first) to halfway to the level below. A pixel is flat when its 3×3 neighbourhood spans less than half a grey level. A floor is a depth window one grey level wide that holds at least a quarter tool footprint of flat pixels, at least as many as the overlapping windows, and twice as many as any window one to one and a half grey levels away. The last rule passes a floor surrounded by slopes but not the even terraces of a quantised ramp. The level goes to the floor's shallowest value. Max step-down then adds evenly spaced levels into any wider gap.
3. **Per-level infill** — The levels' areas nest, so they are all held in one map of how many levels reach each tool-centre position; each level keeps only its regions' bounding boxes, and a region's mask is rebuilt from the map when it is needed. At level z, the tool-centre positions whose erosion reaches z (with Pocket's half-grey-level tolerance) are cleared with Pocket's per-region infill (see [Pocket Pipeline](#pocket-pipeline) step 3) at depth z, one flat pass per level. The regions of every level go to one shared thread pool before any level's are collected, so the levels compute in parallel too. A deeper level's set lies inside a shallower one's, so the area it sweeps was already cleared to the level above, and it removes at most one level spacing. If Avoid cutting air is on, each level's air runs are removed (see [Air-cut pruning](#air-cut-pruning)), whose one-pixel lateral tolerance keeps a level that retraces one of an earlier step's levels from keeping slivers along every wall.
4. **Region forest** — Each connected region at one level lies inside exactly one region of the level above, its parent.
5. **Ordering** — Depth-first through the forest: after a region, the nearest uncut child of the deepest region that still has one, so each cavity is cleared to the bottom before the next. A region whose segments were all removed as air counts as cut. Within a region, segments are ordered as in Pocket's step 5.
6. **Linking** — Within a region, as in Pocket's step 6. The geodesic links follow the floor left by the regions cut so far (each region at its own level), capped at the current level, so a link that leaves the current region stays on a cleared floor rather than rising to the stock surface. Between regions the tool retracts.
7. **Simplification + result simulation** — Same as Raster. The accessible surface is the tool's reach, capped at the band's max, and equals that of a Raster Scan with the same tool, Z range and Extra offset. The terraces the step leaves are not part of it; they count as residual (see "Residual from prior step" under [Process Region](#step--operation--process-region)).

---

### Pocket Pipeline

Pocket shares Raster's kernel + accessibility (morphological opening) stage, but replaces Raster's per-pixel varying depth with a single flat floor at Target depth.

1. **Kernel + accessibility map** — Same `_build_kernel`/grey-erosion/grey-dilation morphological opening as Raster, but without Raster's own Extra offset kernel inflation: Pocket's Boundary offset (step 2 below) is a lateral-only push applied after this stage, not a depth-shaped kernel change, since Pocket's cut depth is already fixed independently by Target depth.
2. **Target-Z interior mask** — Every position whose tool-centre erosion (the same surface Contour extracts its iso-depth contours from — never the dilated/opened accessible surface, which would let the tool centre travel right up to a boundary only reachable via a nearby centre position) is at least Target depth (normalised, with the same half-grey-level epsilon Contour uses so flat regions land firmly inside the mask rather than teetering on a quantisation boundary) is pocket interior. If Boundary offset is set, this mask is then eroded by a disk of that radius, retreating the tool-centre path further from the pocket wall — the same "away from the boundary" push Cutout applies to its own silhouette mask (see [Cutout Pipeline](#cutout-pipeline) step 1), just implemented as an erosion here rather than a dilation since Pocket's mask already represents the safe interior rather than the material being cut around — before Process Region gating (if active) is combined with (not replacing) it, using Z-threshold as the residual tolerance exactly as Raster does.
3. **Per-region infill generation** — The interior mask is split into connected regions (`scipy.ndimage.label`). Each region gets its own onion-skin ring chains, offset from that region's own boundary (inward from its outer boundary, outward around each hole), or its own scan-line grid, fitted to that region's bounding box rather than the full stock. Gating uses each region's own label mask, cropped to its bounding box, so two disjoint regions with overlapping bounding boxes never double-cut each other's pixels. The regions are independent, so they are computed in parallel on a thread pool, as many at once as there are CPU cores and as fit in half the memory available to them (about 80 bytes per pixel of a region's bounding box for Onion Skin, 32 for Zig-Zag; a region that fits nowhere runs alone). The available memory is read again before each region starts, never counting more than was available when the step started, so memory another program takes meanwhile lowers the number of regions computed at once, down to one. The result is the same as computing them one at a time. An Onion Skin ring chain that erodes down to a narrower neck than expected and splits into multiple sub-islands (a dumbbell-shaped region) has each sub-island chained independently, and wherever the rings leave material standing (mostly with a Step-over above 50 %), spines along the region's medial axis are added to its chain — see [Onion skin pocket pattern](#onion-skin-pocket-pattern). For a Zig-Zag scan direction, each region's own un-eroded boundary contour (one ring, plus one ring per interior hole/island) is also extracted here via `skimage.find_contours`, for step 6's contour linking to use. See [Climb / conventional cut direction](#climb--conventional-cut-direction) for what Climb/Conventional/Either mean for each scan direction, applied independently within each region.
4. **Depth-slicing (multi-pass)** — Since every pocket point targets the same flat floor Z, this slices a constant depth rather than Raster's per-pixel terrain, the same mechanism Cutout uses for its own constant Cut depth. If Avoid cutting air is on, air-cutting runs are then removed from each pass (see [Air-cut pruning](#air-cut-pruning)); every piece of a split segment keeps its region, so Zig-Zag and Onion Skin still order one region at a time.
5. **Path ordering** — For Onion Skin, the chains are ordered along each region's level graph, nearest-first among the chains whose predecessors are cut, across all regions together (see Chain order in [Onion skin pocket pattern](#onion-skin-pocket-pattern)). For Zig-Zag, one region's own sweep always completes before the next region's begins — never interleaved — and each region enters from whichever of its own two extreme lines (e.g. top-left vs. bottom-right corner for a 45° sweep) is nearer the incoming tool position, the same choice Raster's own locked-direction sweep already makes for a single scan area, just now scored per region instead of across every region's segments pooled together; see [Zig-Zag per-region ordering](#zig-zag-per-region-ordering).
6. **Terrain/contour linking** — For a Zig-Zag scan direction, a short gap between two segments is bridged by walking the region's own boundary contour from step 3 whenever both gap endpoints lie on it (within a couple of pixels) — since every Zig-Zag segment already starts and ends on that same boundary, this reuses the exact ring rather than approximating it, and stays correct across a concave notch that splits one scan line into several segments, since walking either direction along a region's own boundary can never leave the region. Every other gap — any non-Zig-Zag scan direction, or a Zig-Zag gap whose two endpoints don't resolve to one shared ring (e.g. it crosses between two different regions, or between one region's outer boundary and an interior hole/island) — falls back to a geodesic path (see [Geodesic terrain linking](#geodesic-terrain-linking)), the same mechanism Raster uses, but following the flat floor abstraction from step 2 rather than the depth map's own relief: within the pocket interior this is constant at the current pass's ceiling, so a short gap is bridged by a level cutting move instead of a retract; a gap that must cross outside the pocket interior rises only to the surface, never dipping to match relief the pocket floor isn't actually cutting to. Longer gaps use retract → rapid → plunge.
7. **Simplification + result simulation** — Same as Raster.

Pocket only clears the interior — it does not cut a wall-finishing pass around the pocket boundary. Every scan direction's own infill lines still stop at the interior mask's pixel-grid boundary, the same stair-stepped edge Raster leaves at any masked boundary — Zig-Zag's contour linking (step 6) only smooths the connecting move between lines, not each line's own endpoint. Onion Skin is the exception: its rings are extracted via sub-pixel marching squares (`skimage.find_contours`) directly, so its outermost ring traces a smoother boundary than the per-pixel stair-step.

V-Carving Clean-up runs this identical pipeline with one substitution: step 1's achievable-depth erosion runs against `compute_vcarve_synth_achievable_depth`'s output — the nearest preceding V-Carving (Hybrid) step's own idealized-V-bit achievable-depth surface (see [V-Carving Pipeline](#v-carving-pipeline)) — instead of the raw depth map, so the clearing tool's kernel is eroded against the V-bit's own achievable-depth surface rather than the flat depth map. Target depth still defaults to 0, but that now means literal Z=0 (see [Step / Operation / Pocket](#step--operation--pocket)) — check its **Auto** box to track the depth map's own deepest point instead (same Auto behaviour as ordinary Pocket; it reads the raw depth map, not this step's own V-bit-eroded reference surface), mirroring what "0 = auto" used to give by default; see [Step / Operation / V-Carving Clean-up](#step--operation--v-carving-clean-up).

---

### Contour Pipeline

1. **Kernel + accessibility map** — Identical to Raster (steps 1–2).
2. **Level planning** — Two modes:
   - *Uniform*: Z-levels at equal Z-increment intervals.
   - With a Z range (lo, hi), uniform levels are lo + i·Z increment (i ≥ 1), the last capped at hi. Adaptive levels take their quantiles only over the tool-centre pixels deeper than lo (those deeper than hi count as hi), hi is always added as the deepest level, and Max step-down gap filling starts at lo rather than at the stock surface. The accessible surface is capped at hi.
   - *Adaptive (CDF)*: Z-levels placed at quantile boundaries of the depth-map pixel distribution. This concentrates levels where many pixels share the same depth value ("plateaus"), so contour lines align with flat areas rather than spanning empty gray ranges. A separate step then bounds the spacing: where two consecutive levels, or the stock surface and the first level, are more than Max step-down apart, evenly spaced levels are added between them, leaving the quantile levels where they are.
3. **Contour extraction** — `skimage.find_contours` traces iso-depth curves at each Z-level on the accessibility map. If Cut direction is Climb or Conventional, every contour is reversed (or not) by a single global rule applied at this stage (see [Climb / conventional cut direction](#climb--conventional-cut-direction)).
4. **Lateral pruning (optional)** — For each level, the distance transform to all committed deeper-level cuts is computed. Contour segments closer than the Lateral tolerance are discarded. Short pruned runs are restored if the retract/plunge overhead would cost more machine time than the cut saves. If Avoid cutting air is on, each level's contours are then also pruned where the tool would cut only air (see [Air-cut pruning](#air-cut-pruning)), with the same short-run restore.
5. **Ordering** — Every hill and every crater is cut strictly top-down, while separate features are cut one after the other. The order follows the contour graph (see [Contour graph ordering](#contour-graph-ordering)): a contour may be cut once the contours above it in its own feature are done. Among the contours that may be cut, greedy nearest-neighbour picks the next one, so the tool follows one feature down until it meets a join (two hills merging below a saddle), then moves to the nearest other branch. A closed contour can start at any point along itself. Pocket's Onion Skin orders its ring chains with the same code, along each region's level graph (see [Onion skin pocket pattern](#onion-skin-pocket-pattern)). Because a contour's climb/conventional correctness comes entirely from its own orientation (set in step 3), not from visiting order, a locked Cut direction only disables reversal (flip) — see [Climb / conventional cut direction](#climb--conventional-cut-direction). There is no 2-opt pass.
6. **Terrain linking** — Same geodesic approach as Raster for short inter-segment gaps.
7. **Simplification + result simulation** — Same as Raster (steps 8–9).

---

### Scallop Pipeline

1. **Kernel + tool-centre surface** — The same planning-kernel grey erosion as Contour and Level Clearing (shared in the cache), lowered by Extra offset and capped at the Z range's max. Ring spacing is measured on this surface, not on the relief: for a ball nose it is the surface of ball centres moved down by R, and the cusp between two cuts depends only on how far apart their ball centres are.
2. **Region** — Raster's Process Region gate, minus the tool-centre pixels no deeper than the Z range's min.
3. **Distance field** — Every pixel's shortest distance along the surface to the start curve, without leaving the region. The surface is taken as the triangles each pixel forms with its eight neighbours; a pixel's distance is the least, over those triangles, of the distance interpolated along the far edge plus the straight line across the triangle. Sweeps in four alternating directions carry the distances outward until nothing changes, revisiting only blocks next to a change. A general-purpose distance transform or a path search on the pixel grid won't do: the first ignores the slope, the second is up to 8 % off. The result is never too short; it is too long mainly obliquely across very steep ground, where the rings then lie closer than needed. From a depth contour, pixels beside the line start at their sub-pixel distance to it, and the field is negative on the shallower side, so that the line itself isn't lost between two pixels on a wall.
4. **Rings** — `skimage.find_contours` at every multiple of the step-over. Several rings can pass between two neighbouring pixels, so walls steeper than the pixel grid get all of theirs. Z is interpolated on the surface at each vertex.
5. **Ridge and crease passes** — The distance field is computed once more, from all rings. *Ridges*: where rings from different sides meet, or the last ring stops short of the region's edge, a strip stays farther than half a step-over from any ring; it gets a pass along its centre line. *Creases*: where the tool touches two sides at once, only a pass along the bottom of the crease finishes what lies between, and rings running beside it would leave far more than a cusp. A crease is where the surface sags below a chord one step-over long by more than twice the cusp. It is placed to the nearest pixel, so on steep flanks about a pixel's width may remain beside it: use a finer canvas if that matters.
6. **Ordering** — A ring may be cut once the nearest pieces of the ring before it are done; ridge and crease passes follow the rings beside them. Among those that may be cut, greedy nearest-neighbour picks the next, with the code Contour uses. A closed ring starts at its point nearest the previous ring's end. If Avoid cutting air is on, air runs are removed first (see [Air-cut pruning](#air-cut-pruning)).
7. **Linking + simplification + result** — Gaps below the tool diameter are linked along the surface (see [Geodesic terrain linking](#geodesic-terrain-linking)). Simplification uses tighter tolerances than elsewhere (see [Ramer-Douglas-Peucker simplification](#ramer-douglas-peucker-simplification)). The result is simulated as in Raster.

### V-Carving Pipeline

All four V-Carving variants share stages 1–2 and 4–8; they differ in how the skeleton is extracted (stage 3), and Hybrid adds waterline contour rings to the path (stage 5).

1. **Kernel + accessibility map** — Identical to Raster.
2. **V-carving mask** — Computes the region to carve:
   - Pixels shallower than Z-threshold are excluded. A Z-threshold of 0 is treated as "not set" and auto-splits at the midpoint of the depth map's own value range instead — otherwise a literal 0 would keep the flat background (always at depth 0) in the mask alongside the artwork, turning the skeleton (stage 3) into the medial axis of the whole canvas rectangle rather than the artwork's own shape.
   - Features narrower than Min feature width are removed by morphological opening.
   - Feature interiors wider than Max feature width (where the tool cannot reach the configured depth) are excluded using the distance transform.
3. **Skeleton extraction** — one of three methods (Hybrid uses Feature Width's):
   - *Depth Map*: medial axis of the mask (`skimage.morphology.medial_axis`). Cut depth at each skeleton point is taken directly from the depth map.
   - *Sub-pixel*: Voronoi diagram of the mask boundary contour. Ridges with a small opening angle — arising from closely-spaced same-side boundary points, not true centrelines — are discarded using the Attali–Montanvert criterion. Remaining ridges are discretised to 1-pixel width. Cut depth follows the depth map but the skeleton geometry is smoother than the pixel-grid medial axis.
   - *Feature Width*: same Voronoi skeleton. Cut depth at each point is derived from the inscribed-circle radius at that point (the radius of the widest circle fitting the mask there), converted to a physical depth via the tool geometry (V-bit cone formula, ball-nose formula, or a Custom profile's edge height at that radius). The resulting depth may exceed the depth map value at that pixel but is always clipped to Max cut depth.
4. **Branch decomposition** — The skeleton is split at junction pixels into polyline branches.
5. **Branch ordering** — Greedy nearest-endpoint ordering across all branches; optional 2-opt.

   *Hybrid only — waterline contour rings*: the skeleton is kept whole (unpruned) and 2-opt is applied to it on its own; contour rings are then appended after it. The rings are extracted from the achievable-depth surface of an idealized V-bit — same angle as the real tool, but just large enough that its cone tapers to a point exactly at Max cut depth (`compute_vcarve_synth_achievable_depth`) — rather than the real tool's surface, so the rings follow where a V-bit's flank can actually reach at each depth regardless of the real tool's diameter. Ring levels are the pass ceilings from Max step-down / Final step-down down to Max cut depth. The rings are extracted on the unmasked surface and only then clipped to the V-carving mask from stage 2, so clipping doesn't invent spurious geometry along the mask edge. They are ordered along the contour graph like Contour's rings (see [Contour Pipeline](#contour-pipeline) step 5), with Cut direction applied to each ring's orientation. The combined skeleton + rings path then continues through the remaining stages. The idealized V-bit's achievable-depth surface is also what a later [V-Carving Clean-up](#step--operation--v-carving-clean-up) step erodes against (see [Pocket Pipeline](#pocket-pipeline)).
6. **Multi-pass depth slicing** — Same mechanism as Raster: branches are split into per-pass sub-segments when Max step-down > 0. If Avoid cutting air is on, air-cutting runs are then removed from each pass (see [Air-cut pruning](#air-cut-pruning)).
7. **Per-pass ordering** — Optional 2-opt.
8. **Simplification + result simulation** — Same as Raster.

---

### Undercut Pipeline

Undercut works in the same normalised depth as the depth map (0 = stock top, 1 = Max cut depth, larger = deeper). On top of the depth map it needs the **gaps**: the air below each pixel's top surface that only a sideways move can reach.

**Dexels.** For each STL source, every surface crossing of each pixel's vertical line through the mesh is recorded. It uses the same pixel grid and barycentric hit test as the heightmap rasterizer. Its first (highest) crossing is the heightmap's value exactly, so the top surface stays bit-for-bit the same.
- **Entering vs. leaving**: a crossing through an upward-facing triangle enters the solid, a downward-facing one leaves it. Facing comes from the triangle's winding. In a closed mesh each shell (the triangles connected through shared edges) is turned to face out of the solid on its own: a shell inside an odd number of other shells bounds a cavity and faces into itself, any other shell faces out, whichever way its triangles are wound. So a body exported inside-out beside correctly wound ones still reads right. A mesh that isn't closed is flipped as a whole if most columns would start by leaving the solid.
- **Coincident crossings** (a line through a shared edge, a grazed rim, two shells touching): crossings facing one way collapse to one, and crossings facing both ways cancel. A column's highest crossings cancelling (a line grazing the silhouette at a vertex or edge) still set the heightmap's top there, so they become a solid of zero thickness at that height: the column keeps its top, and the air below it stays a gap.
- **Bad columns**: a column whose crossings then don't alternate enter/leave keeps only its top crossing, which reads as solid down from the top.
- **Caching**: dexels are built on demand from the source's mesh when an Undercut step first needs them, and re-built when the source's raster changes. They aren't saved with the project.

**Gaps.** Each source's crossings pass through the same chain that turns its heightmap into depth: normalisation by the mesh's bounding-box z range (its lowest point at Max cut depth, its highest at the surface), the z=0 colour, then the Depth range. A gap that starts at full depth to within rounding, under a bottom face resting on it, is no gap.
- **Which pixels**: a source's gaps are used only at canvas pixels where that source produces the composite's top surface (full opacity, and at full coverage its own placed depth equal to the composite's). This keeps the composite authoritative for the top surface whatever the blend modes, and lets a layer covering the STL hide its undercuts. Where several sources qualify, the topmost wins.
- **Partly covered pixels**: along a resampled source's outline (any Offset, Rotation or Scale other than 1:1, in the preview — at Compute a placed STL source is rasterized on the canvas grid and has none), a pixel is covered only in part, and the composite blends the source with what lies beneath: the lower layers' composite, or the background. The source still produces the top surface there if the composite equals that blend. What lies beneath is taken as solid from its own top down, so the source's air at that pixel (above its top, and in its gaps) only counts between the composite's top and that top. Over a full-depth background, the outline of a lip keeps its air down to full depth; over uncut stock, it gets none.
- **Sampling**: for a source rasterized at its placement (see [File Menu](#file-menu)), gaps come from that raster's own dexels at the same canvas pixel. Otherwise they're taken from the nearest source pixel, with Offset, Rotation, Scale and Mirror applied as in compositing. Gaps are clipped at full depth and moved onto the margin-padded grid.
- **Polarity**: a source whose polarity is inverted (deeper for higher z) contributes no gaps, with a warning.

**Tool model.** With its tip at depth d, a rotationally symmetric cutter fills depths [d − hi(r), d − lo(r)] in each column at distance r from its axis. lo is the underside's height above the tip, hi the top's:

- *Lollipop*: lo = R − √(R² − r²), hi = R + √(R² − r²)
- *T-Slot*: lo = 0, hi = Head height
- *Dovetail*: lo = 0, hi = min(Head height, (R − r)·tan(Dovetail angle))
- Over the neck (r ≤ neck radius) hi is unbounded: the neck runs on upward. A shank wider than the neck is checked separately, as a flat cylinder that must stay above the top surface from Neck length above the tip upward.

This model needs every vertical line through the tool to meet it in one stretch. That holds for any head whose widest point is followed by a neck that never widens. Extra offset grows the tool by a sphere of that radius (the exact Minkowski sum). Because the tool is rotationally symmetric, the nearest point of the tool to any point lies in that point's meridian plane, so the sum is taken on the (r, height) profile rather than on the pixel grid.

0. **Gaps at the top** — A gap whose ceiling is its column's top surface (a partly covered outline pixel, whose top blends the source with what lies beneath, or a grazed rim of zero thickness) has no solid above it, so before anything else it's merged into the open sky: the column's top drops to the gap's floor. Every later stage — the plunge surface included — then sees the same air in that column, so no false undercut zone rings a resampled source's outline.
   - **Narrow air** (Min. overhang width w): the gaps are opened depth by depth, as if each depth's air were a binary image opened with a w × w square of pixels: air no w × w block of columns holds at that depth goes. A gap is then kept whole if any of its depth survives, and dropped otherwise. What goes is air narrower than w pixels at every depth, a feature narrower than the pixel grid that only some pixel centres land in: a faceted wall leaning out a few hundredths of a mm where its vertices at different heights don't line up, or a blade along a sharp crease. A Lollipop's rim fills only a sliver of depth in a column at its radius, so it would fit into such air, and bridging would join those positions along the wall into long cuts. Keeping a surviving gap whole, rather than only the depths the opening keeps, keeps the thin air at an overhang's edges: where a sloping ceiling or a cone's lip thins out, the square fits only where the grid happens to place enough columns, and cutting the level's ring there into fragments would leave the edge uncut. With Open undercuts **Skip, back uncut** or **Skip, back already cut**, only enclosed air is cut, and enclosed air beside air open below would pass for wide: a frame wall leaning out a hair over the through-cut air under a bar holds a sliver of enclosed air one column wide, with the bar's open air beside it at the same depths, and the rim would be cut along the wall. So in those modes an enclosed gap must pass the same test among the enclosed gaps alone; open gaps are tested among all air. Taking air as solid can only cost cuts, never gouge. The Show overhangs overlay runs the same filter (`undercut.prepare_gaps`), with the displayed step's width and mode.
     The opening runs in `gap_opening.py`: erosion keeps the depths where all w columns of a row (then of a column) of the block hold air, dilation the depths any of them does, each pass sweeping the sorted interval ends of the w source columns (compiled with numba when it's installed, a numpy version otherwise). Rows go in bands with a halo of w − 1 rows, sized to a fixed budget, so its memory stays close to one more copy of the gaps.
   - **Open undercuts, Skip, back uncut**: every remaining gap whose floor lies at full depth (the Show overhangs overlay's open-below kind) is dropped, so later stages see solid there. Merging gaps at the top comes first, so air open both above and below still counts as open sky.
1. **Plunge surface** — The depth map is grey-eroded with lo, exactly like the other algorithms' accessibility map. This gives the deepest tip depth a vertical plunge from above reaches at each pixel; with a wider shank, the shank's own limit is folded in. **Clear sky** at depth d is wherever this is at least d: there, the tool can move straight up and down.
2. **Levels** — Uniform, Level step-down apart, inside the Z range by Contour's rule (lo + i·step, the last capped at hi). Levels where the tool's underside lies above every gap's ceiling are skipped.
3. **Floor and ceiling** — In each column, the tool's underside at depth b is in (or, inside solid, just below) the deepest gap whose ceiling is above b. That gap's floor and ceiling are the column's floor F and ceiling C. Columns with no such gap have the top surface as floor and open sky above.
   - **Underside depth**: b = d − lo, which differs across a Lollipop's footprint. At the head's rim it is up to R above the tip, so cutting a groove's lower arm can put the tip below a thin flange while the rim of the head is still in the groove above it. The footprint is therefore split into bands of similar lo, a pixel's worth of depth thick (at most 8 bands), and each band takes F and C at its own middle b. A flat underside (T-Slot, Dovetail) is one band, and so is any level where no gap ceiling lies between the bands' depths.
   - **Safety**: whichever gap a column takes, the clearance test below only accepts the tool where its whole stretch in that column lies inside that gap, so a wrong pick can only reject positions. That happens only next to solid thinner than half a band.
4. **Clearance** — The tool fits between floor and ceiling where grey_erosion(F, lo) ≥ d (underside clear of the floor) and grey_dilation(C, hi) ≤ d (top and neck clear of the ceiling), each taken over every band with that band's F and C.
   - **Field g**: the smaller margin of the two (and the shank's), or the clear-sky margin where that is larger, since the tool also fits wherever it can plunge. g ≥ 0 is the free set.
   - **Safety**: each test only ever accepts positions where every part of the tool lies in air, so their union never gouges. It can be overcautious where a tool part would sit above a layer thinner than the tool.
   - **Cost**: the two morphology passes run only in windows around pixels that use a gap. Elsewhere g is the clear-sky margin.
5. **Undercut zone** — Free but not clear sky: positions that only a sideways move reaches.
   - **Open undercuts, Skip, back already cut**: the zone is narrowed to positions where the tool is in enclosed air. Where the tool fits, it lies inside the gap each column of its footprint picked in stage 3, so these are the positions whose footprint, band by band, holds a column whose picked gap is enclosed (floor above full depth). Only ring stretches there are cut (stage 6); the free set, and with it escape paths and links, still includes the open gaps' air.
6. **Rings** — The waterline is the zero contour of g (`skimage.find_contours`, sub-pixel). Roughing rings are contours of the free set's distance transform at multiples of Step-over.
   - **Which stretches**: only stretches inside the undercut zone are cut, each extended by one point into clear sky. A contour point counts as inside where it isn't clear sky and the gap gives it more room than a plunge (g above the clear-sky margin). Testing the clear-sky margin alone would fail on a waterline that clear sky forms by itself (an ordinary wall next to an overhang): there g equals the clear-sky margin and both sit at the threshold, so the test flips from point to point and breaks the wall into tiny stretches.
   - **Credible room**: a contour point also needs a pixel beside it that vouches for the room: one in the undercut zone, or a blocked one (not free, not clear sky) where the gap takes away at least half of the plunge's collision (g ≥ ½ · clear-sky margin, both negative). Between a clear-sky pixel and a blocked one, g's zero contour lies outside the clear-sky margin's wherever g is the larger at the blocked pixel, but a gap can lift g there without giving room. Take a frame wall leaning out a few hundredths of a mm where a bar meets it, as a faceted mesh gives it: a pixel of the wall then holds air over the bar, which the head's rim, above that air at this level, can't reach. The gap only lowers how deep the tool would collide there once it's well inside the wall, and the interpolation alone would move the waterline. Without this condition, short pieces at such pixels, bridged along the contour, cut the whole wall. A real overhang a head reaches under by less than a pixel still counts: there the gap takes away most of the collision at the blocked pixel.
   - **Bridging**: a stretch outside the zone between two cut stretches of one contour is cut along the contour too, if it's no longer than the link limit below. Every contour point is free, and following the contour is cheaper than an escape, retract, plunge and re-entry.
   - **Orientation**: Climb reverses every contour, by Contour's rule. With Either, an open stretch is entered from whichever end is nearer (stage 7), so consecutive stretches run back and forth.
   - **Order**: at each level, chains are built one connected undercut region at a time, and within a region rings are cut from the outermost (nearest open sky) inward, so each ring takes one Step-over and the waterline comes last. A region's adjacent stretches therefore follow each other and can be linked (stage 7), even when the level's other regions lie close enough to be computed together.
7. **Escape paths** — Per level, a minimum-cost path search (`skimage.graph.MCP_Geometric`) runs inside the free set, eroded by a pixel so links can't graze the part, from the clear-sky set, also eroded by a pixel. Every path into clear sky enters it through its edge, so the search starts at the clear-sky pixels on that edge and runs only through the free pixels outside clear sky, with a separate search per window around them.
   - **Seams and lead paths**: every chain starts with the path from clear sky to a ring's cheapest seam, and ends with the path from its last point back out.
   - **Links**: consecutive rings at one level are joined by a straight move when it stays free, is no longer than the larger of the tool diameter and the retract break-even length (see [Air-cut pruning](#air-cut-pruning)), and crosses material not yet swept only for about the distance to the next ring, plus a Step-over and a pixel for a slanted approach. Without that last condition, a link from a stretch's end to the start of a longer next stretch would run along the band the next stretch cuts, cutting it ahead of time. Swept counts as: points further from the part than the ring cut last, clear sky, and with Open undercuts "Skip, back already cut", every position where the head isn't in enclosed air (the back has cut that air already).
   - **Going back**: with Climb or Conventional, consecutive open stretches all run the same way, so the next one starts about a stretch's length from where the last one ended, too far for a straight link. The tool can instead go back at depth along an open stretch cut earlier at this level, traversed backwards, then step inward to the next stretch's start. The stretch gone back along lies in the same connected undercut region of this level as the stretch cut last and the next one, so the tool never crosses between regions this way. Through that stretch it moves only where the tool has already been, so it cuts nothing, and the direction lock is kept. The stretch it goes back along lies far enough outside the ring cut last to keep half a Step-over between the tool and the wall just cut, and never less than 2 pixels, since a traced contour and its simplification each lie within about a pixel of the ring. With a Step-over of at least 2 pixels that is the previous ring. The two straight moves at its ends stay free; the move onto it crosses only swept material, and the move off it onto the next stretch meets a link's condition on material not yet swept. It's taken when its length is no more than the link limit plus the escape, the lead-in and the rapid travel it saves (feed time); otherwise the tool escapes and retracts as before. At each level, the first two stretches have no earlier stretch far enough out, so the tool retracts after the first one.
   - **Unreachable stretches**: a stretch whose free region doesn't connect to clear sky at its depth is skipped and counted in a warning. A chain whose end has no escape retraces itself back to where it started.
8. **Order** — Chains are grouped by connected undercut region and the regions are visited nearest-first; within a region, levels run top-down. A chain that goes back along a stretch of an earlier chain almost always shares that chain's region. Where it doesn't (its cutting points mostly lie in another region), it joins the region of the earliest chain it goes back along, so it always runs after the stretch is cut; the two regions stay separate.
9. **Simplification + result** — Ramer-Douglas-Peucker at one pixel along the rings and links, like Contour: a contour along a wall that the pixel grid can only place on whole pixels comes out as a staircase of about half a pixel, which this tolerance smooths away. Lead paths are simplified at half a pixel, so they stay inside the free set eroded by a pixel that they were searched in. The result map is the previous step's, unchanged, as explained in [Step / Operation / Undercut](#step--operation--undercut).
10. **Links between chains** — Each chain ends and the next one starts in clear sky at its own level. If the straight move between them, at the shallower of the two levels, stays in clear sky, the chain runs on through it to above the next chain's start: it first rises at its end if the next level is shallower (the end is clear sky at its own level, so the column above it is free). The next start is clear sky at its own level, so [G-code generation](#g-code-generation) finds the two chains touching and descends there straight through the air instead of retracting. The move is taken up to the larger of the tool diameter and the retract break-even length (rise included), like a link at one level. A move that dips into the part, even by a fraction of a pixel, retracts as before.

Every segment starts in clear sky at its own constant depth and ends in clear sky: at that depth, or after a link (stage 10) at the next segment's start, at the shallower of the two levels. [G-code generation](#g-code-generation)'s retract → rapid → plunge between segments, and its descent between linked ones, is therefore always a vertical move in open air. Ramp-in and back-off are the exceptions: they would move sideways under the overhang while rising, so Undercut steps don't apply them.

---

### Cutout Pipeline

Cutout doesn't share Raster/Contour/V-Carving's kernel + accessibility (morphological opening) stage — since it's a straight-wall cut, only the tool's lateral radius matters, not a depth-shaping kernel — and it ignores Process Region gating entirely, always working from its own Split level against the current depth map regardless of what any prior step accomplished.

1. **Silhouette mask** — Splits the depth map into "object" and "background" at Split level. Because depth map polarity — whether the object is the deeply-cut region or the shallow/uncarved region left standing proud of a deeply-recessed background — depends on how the source was authored, both split directions (`<=` and `>=` the threshold) are tried; whichever produces a workable mask (neither empty nor spanning the entire canvas) is used. A Split level of 0 is treated as "not set" and auto-splits at the midpoint of the depth map's own value range instead. Interior holes are then filled — keeping only the outer perimeter of each shape — and the result is dilated outward by the tool radius plus Boundary offset, so the traced boundary already accounts for the tool's own width.
2. **Contour extraction** — `skimage.find_contours` traces the outer boundary of the dilated mask. If Cut direction is Climb or Conventional, every contour is reversed (or not) by the same single global rule Contour uses (see [Climb / conventional cut direction](#climb--conventional-cut-direction)).
3. **Tabs (optional) + depth-slicing (multi-pass)** — If the Tabs dress-up is enabled (see [Step / Dress-up](#step--dress-up)), each traced loop's Z is first raised to Tab height for a Tab width-wide, optionally tapered (Tab angle) stretch around each of Tab count evenly-spaced points, before depth-slicing runs. Every other point of every traced loop targets the same full-depth Z (Cut depth) — unlike the other algorithms' per-pixel varying depth — so Max step-down / Final step-down normally just produce a sequence of identical loops at progressively deeper ceilings; with tabs, a roughing pass instead stops short wherever a tab's raised Z has already been reached, so a tab is respected by every pass it would otherwise be cut through by, not just the final one — the same per-point "stop once the target depth is reached" mechanism as the [Raster Scan pipeline](#raster-scan-pipeline)'s depth-slicing step, which handles per-pixel varying depth there. If Avoid cutting air is on, air-cutting runs are then removed from each pass (see [Air-cut pruning](#air-cut-pruning)) — including anywhere a previous Cutout step already cut all the way through — turning a partly-pruned closed loop into an open segment.
4. **Ordering** — Greedy nearest-endpoint ordering per pass, with support for closed-loop rotation; optional 2-opt. No terrain linking: unlike Raster/Contour, there's no surface underneath to route a gap-bridging move along, since this is a flat through-cut, so gaps become a plain retract → rapid → plunge instead.
5. **Simplification + result simulation** — Same as Raster.

Because Cut depth is typically deeper than Max cut depth, a genuine through-cut clips to the same depth-map value (1.0) as ordinary full-depth relief carving elsewhere in the project — the two would otherwise be indistinguishable in the Step Result view. To keep them distinguishable, the result carries a second, separate channel recording exactly which pixels were actually cut all the way through (deeper than Max cut depth — a shallower Cutout pass is just an ordinary partial cut, not a hole, and needs no special marking); the Step Result view renders those pixels fully transparent, showing a distinct highlight colour through instead of the ordinary depth grayscale. A tab only counts as "cut all the way through" once its own raised Z has actually reached Max cut depth or deeper — a tab shallower than that renders as an ordinary partial-depth grey in the Step Result view, not a hole.

---

### Registration Holes Pipeline

Like Cutout, Registration Holes is a flat, straight-wall End Mill cut with no kernel/accessibility stage and no Process Region gating; unlike Cutout, it doesn't read the depth map at all.

1. **Hole placement** — Hole centres are computed in stock coordinates (the stock's bottom-left corner, margin included, is 0,0), spanning pixel centres like every other algorithm, so a flip axis through the stock centre is exactly the depth map's own centre line. **Vertical axis**/**Horizontal axis** put two holes on the centre line, Edge inset from the two stock edges it crosses. **Diagonal** builds an L: the flip line is the 45° line through the G-code origin (for Center, the line through the stock centre in the chosen direction); the corner hole sits on that line, Edge inset from both edges at the line's origin end (for Center, at the far end of the line's centred square of side min(W, H)); the two arm holes sit Spacing from the corner hole along the two stock edge directions pointing into the stock. Reflecting across the flip line fixes the corner hole and swaps the arm holes, so every pattern maps onto itself. The centres are then converted to G-code coordinates for the selected origin.
2. **Boring** — Holes are visited nearest-first from the origin. Each is a single segment for a helix — Z=0 down to Hole depth along a circle of radius (Hole diameter − tool diameter)/2, at an equal Z drop per revolution no larger than Max step-down, then one flat revolution at full depth and a move to the centre — or, when Hole diameter is within 0.02 mm of the tool diameter, a peck per Max step-down. The pecks share one XY position, and [G-code generation](#g-code-generation) only retracts between segments whose XY differs, so each peck but the last carries its own feed-rate lift back to Z=0.
3. **Result simulation** — Same as Raster, unioned with the previous step's result. A hole deeper than Max cut depth is marked as cut all the way through in the same separate channel Cutout uses (see [Cutout Pipeline](#cutout-pipeline)), so it shows as a hole in the Step Result view.

The **Processing Mask** view shows the finished holes, placed exactly as this pipeline places them.

---

### Supporting Algorithms

#### Air-cut pruning

Used by **Avoid cutting air** in every algorithm. A tool centred at c with its tip at depth z removes material at c+d down to z − k(d), where k is the tool's depth-offset kernel. Where the previous step's result map (the cumulative removed depth, zero when there is no previous step) is r, the tool cuts nothing iff z ≤ r(c+d) + k(d) at every d of the footprint. The minimum of that bound over the footprint — the deepest air-only tip depth at each centre — is a grey erosion of r by the tool kernel, the same operation that builds the achievable-depth surface from the depth map. It uses the real tool kernel, not one widened by Extra offset, since this is about where the tool physically touches material. For Cutout, pixels a previous Cutout step cut all the way through are treated as having no material at any depth.

**Path offsets.** The previous step's result map is simulated from its simplified path, which lies up to a pixel off the ideal one (RDP), with every sample rounded to a pixel. A pass retracing it finds "material" up to a pixel thick horizontally between the two: along a wall that strip is as tall as the wall, on sloped ground the slope times a pixel, and the pass would be kept although the earlier step already cut there. So a centre also counts as in air at a depth if the tool is in air there at any of its 8 neighbours (a 3×3 maximum filter of the bound). This only ever deepens the bound, so it can leave material no more than about a pixel thick horizontally — about the accuracy of the result map itself — and never adds cutting.

Each pass segment is sampled every half pixel along its length. A sample cuts material only if it's deeper than that bound by more than one grey level (so pixel rounding doesn't count as cutting). The result is a run of cutting and air samples along each segment:

- Air runs at a segment's start or end are always trimmed, since that adds no retract.
- An air run in the middle is removed only if it's at least as long as feed rate × 2 × (Safe height + depth) / Rapid feed, the distance the tool could feed in the time an extra retract and plunge take. Shorter air runs are kept. A closed loop is first rotated to start in its longest air run, so removing that run doesn't split the loop.
- Each cutting run is extended by one sample into the air on both sides. Its ends then lie within half a pixel of the true air/material boundary, on the air side, so no material is left behind.

Kept pieces keep the segment's original vertices plus the two boundary points, and keep their direction of travel, so Climb/Conventional stays valid. Only earlier steps count as removed material: within one step, depth-slicing already drops points that don't go deeper than the previous pass at the same position.

#### 2-opt TSP path reordering

Iteratively tests whether reversing a contiguous block of segments reduces total travel cost. The cost function accounts for whether a gap qualifies for terrain-linking (feed-rate cost only) or requires a retract + rapid + plunge (fixed overhead + distance).

#### Climb / conventional cut direction

With a clockwise spindle (`M3`, the default G-code preamble, editable under File → Settings), a cut keeps uncut material on the tool's right for climb milling and on its left for conventional milling. Raster and Contour each apply this as a single, cheap, upfront reversal rule rather than analysing each segment's surrounding geometry:

- **Raster (Horizontal/Vertical)**: horizontal scan lines default to left→right and vertical lines to top→bottom. Climb keeps horizontal lines as extracted and reverses vertical lines; Conventional does the opposite.
- **Raster (Diagonal)**: 45° lines default to run from their top-right end toward their bottom-left end; 135° lines default to run from their top-left end toward their bottom-right end. Climb reverses both (bottom-left→top-right for 45°, bottom-right→top-left for 135°); Conventional keeps both as extracted.
- **Raster (Coil)**: there is no per-segment reversal — Phase 1 always generates a single continuous, correctly-wound coil directly, so Climb/Conventional instead pick which way that coil winds. For Outside-In, Climb winds clockwise and Conventional winds counter-clockwise. Inside-Out is the exact point-reversal of that same path (see [Coil raster pattern](#coil-raster-pattern)) — and because reversing a wound path preserves its climb/conventional character while flipping its travel direction, the winding sense that produces a given label flips too: Inside-Out Climb winds counter-clockwise and Conventional winds clockwise. This matches the same real-world convention as milling a pocket's boundary from the inside versus the outside. Spiral follows the same rules: the same winding sense per label, and Inside-Out is the point-reversal of Outside-In (see [Spiral raster pattern](#spiral-raster-pattern)).
- **Contour**: `skimage.find_contours` always keeps higher-valued pixels on a fixed side of the direction it returns a contour in, regardless of whether that contour encloses a peak or a valley, open or closed. Climb keeps every contour as extracted; Conventional reverses all of them.
- **Scallop**: the same rule on the distance from the start curve. Rings are cut from there outward, so the uncut material lies where the distance is larger, and one global choice keeps it on the right (Climb) or left (Conventional). Ridge and crease passes have material on neither or both sides; they have no climb sense.

Once a direction is locked, reversal is off the table everywhere, but how much freedom ordering keeps differs between the algorithms — it depends on whether correctness is a property of one segment alone or of the visiting sequence:

- **Raster (Horizontal/Vertical/Diagonal)**: correctness depends on visiting order, not just each segment's own direction — a segment cut out of turn could put a still-uncut line's material on the wrong side even though its own travel direction is correct. So consecutive cuts are restricted to the current raster line or the immediately next one in the active sweep direction (grouped by y for Horizontal, x for Vertical, x-y for Diagonal 45°, x+y for Diagonal 135°), and a line can never be visited out of turn. Depth-slicing for multi-pass roughing can fragment a line into several short segments, leaving some unvisited when a greedy jump favours a closer line further along; when the sweep reaches one edge of the map with segments still unvisited elsewhere, both the sweep direction and each newly-visited segment's travel direction flip together and it resumes from that same edge, oscillating back and forth until nothing is left. Reversing progression and per-segment travel together preserves which side carries uncut material, so every line-to-line transition stays climb/conventional-correct; 2-opt is skipped, since its block-reversal move would undo the forced direction.
- **Raster (Coil)**: the generated leg order already is the correct visiting order — a locked direction always leaves it untouched rather than attempting a raster-style oscillating sweep, which assumes independent parallel lines and doesn't generalise to a coil's alternating row/column legs. Reordering is only ever a travel-time concern for Coil (see [Coil raster pattern](#coil-raster-pattern)), never a correctness one, since climb/conventional correctness is baked into the winding direction chosen at generation time.
- **Contour**: correctness comes entirely from each contour's own fixed orientation (set in the single global reversal rule above), not from visiting order, so locking direction doesn't restrict which contour is visited next beyond the contour graph's top-down order. It only removes the flip option (a closed contour can still start at any point along itself, just never reversed).
- **Scallop**: as for Contour; locking only removes the flip option.

This trades some travel-time optimisation for a mechanically consistent cut.

#### Coil raster pattern

Outside-In generation works in two stages. First, the work area's row and column step-over grid lines — each independently rounded to fit the work area exactly, so non-square depth maps are fully covered on both axes — are traced in pure array-index space using the classic "spiral matrix" traversal (top row, right column, bottom row, left column, shrinking inward one ring at a time), clockwise or counter-clockwise depending on Cut direction (see [Climb / conventional cut direction](#climb--conventional-cut-direction)). Second, that sequence of adjacent grid points is run-length-encoded into maximal straight legs, each a fixed row or column with a start and end index; this automatically absorbs the degenerate case of a ring shrinking to a single row or column wide, with no special-casing needed. Inside-Out is generated by reversing the entire Outside-In leg sequence — both the leg order and each leg's own point order — rather than being built independently from the centre outward; reversing a wound path preserves its climb/conventional character while flipping its travel direction, which is why the winding sense that produces a given Climb/Conventional label inverts between Outside-In and Inside-Out.

Because consecutive legs always share their corner point exactly, Path ordering (see the Raster Scan pipeline above) can detect whether a pass is still a single unbroken chain and, if so, leave it untouched — reordering an already-optimal path can only be a no-op at best. This also sidesteps a failure mode of naive greedy nearest-endpoint search: its search anchor is the tool's assumed start position, which can coincide exactly with a *non-initial* vertex of the coil (for example, the G-code origin corner corresponding to the boundary between two rings rather than the coil's true start). Without the unbroken-chain check, that exact-distance tie makes greedy search pick the wrong leg first and chain through a run of further ties, closing each ring into a standalone rectangle linked to the next by a diagonal jump instead of preserving the coil. Once depth-slicing (multi-pass roughing) or region gating (a masked refining step) has actually fragmented a pass into disconnected pieces, this check no longer holds and ordering falls back to ordinary greedy/2-opt reordering among the fragments, exactly as for any other pattern — there is no longer a single correct order to preserve at that point, so travel-time optimisation is the right goal again.

#### Spiral raster pattern

The rectangular Coil turns 90° at every corner of every ring, forcing the machine to slow down there. A plain round (linear) spiral would avoid that, but clipped to a rectangular work area it breaks into many pieces joined by rapids. Spiral combines the two: one continuous curve that is a linear spiral at the centre and gradually morphs into the work area's rectangle toward its edge.

Its rings are rounded rectangles. For a work area with half-width *hx* and half-height *hy*, let *m* = min(*hx*, *hy*); the ring at level *t* (0 at the centre, *m* at the edge) has half-extents (*hx* − *m* + *t*, *hy* − *m* + *t*) and corner radius ρ(*t*) = *t*·(1 − *t*/*m*). Near the centre ρ ≈ *t*, so the rings are circles (a square work area) or stadiums around the centre line (an oblong one), each the true offset of the previous, i.e. a linear spiral. The radius peaks at a quarter of *m* halfway out and falls back to 0 at the edge, where the ring is the work area's own rectangle with sharp corners. Each ring is traversed by arc length from the midpoint of its top-left corner arc, which on the outermost ring is the top-left corner where the rectangular coil also starts.

Rings whose corner radius shrinks outward are not offsets of each other, so the band between two neighbouring rings is wider at a corner than along a side. Ring spacing therefore varies with *t*. At every level it is the largest increment that keeps the band at most one Step-over wide along the sides and, at the corners, no wider than the diameter of the largest circle fitting between two of the rectangular coil's own sharp corners one Step-over apart (2√2/(1 + √2) ≈ 1.17 Step-overs). So Spiral never leaves a wider gap than Coil does. Rings sit one full Step-over apart near the centre, where they are concentric circles, but more tightly in the middle zone, where large corner radii no longer shrink with the ring. The path is typically 25–30% longer than the rectangular coil. The per-level spacing is integrated across the work area, and the result is rescaled to a whole number of turns ending exactly at the centre. The spiral then moves inward continuously, level by level, within each turn rather than stepping between rings, so the spacing changes without kinks. Outside-In first traces one closed ring around the outermost level, so the edge is cut completely, as by the rectangular coil's first ring, and then follows the spiral inward. Away from the edge's own sharp-cornered rings and the last half-turn into the centre point, the curve's radius stays at least about one Step-over. Line offset shifts the spiral by that fraction of a turn: at every angle, a 50% path runs midway between two neighbouring turns of the 0% path (for the round centre, this is the same spiral rotated by 180°). A second step with 50% Line offset therefore cuts exactly between the turns of a first step at 0%, as for the parallel scan lines. Its first turn starts at the same top-left corner and moves inward between the first step's outer ring and first turn, and both paths end at the centre. This only interleaves when both steps wind the same way. Outside-In and Inside-Out with the same Cut direction share the same curve, but Climb and Conventional wind in opposite directions, so their spirals cross.

Winding, Inside-Out reversal, gating and path ordering all work as for Coil (see [Coil raster pattern](#coil-raster-pattern) above): Climb/Conventional pick the winding sense, Inside-Out is the point-reversal of Outside-In, an ungated pass is one unbroken segment that ordering leaves untouched, and a pass that depth-slicing or region gating has fragmented is reordered like any other.

#### Onion skin pocket pattern

Outside-In generation works ring by ring. One Euclidean distance transform of the region's own mask gives every pixel's distance to the region's outside; the pixels farther than k Step-overs make up shrunk mask k, the region offset inward by exactly k Step-overs (to within a pixel, however many rings there are; the first is the same as a binary erosion by a Step-over-radius disk). Each shrunk mask's boundary is extracted with `skimage.find_contours` (the same sub-pixel marching-squares technique Contour uses for its iso-depth contours), giving the rings of each erosion step: the shrunk outer boundary and one ring around each hole. A run of rings that follow one another from step to step — the outer boundary shrinking inward, or a hole's boundary growing outward — is a *track*, and each track is stitched into one continuous chain rather than a series of separately-retracted loops. Each ring is traversed in full, entering and leaving at the same point, its *seam*, and the move from one ring's seam to the next ring's seam is cut as an ordinary in-material move, not a rapid. That move is an S-shaped link wherever one fits: two circular arcs (a biarc), the first leaving the finished ring along its own direction of travel, the second arriving tangentially on the next ring, each with a radius of at least one Step-over, so the tool changes ring without a sharp turn. With rings one Step-over apart, arcs of that radius put the next ring's seam about 1.7 Step-overs further along than the previous one, so the seams spiral forward from ring to ring. Both rings are still cut in full, so the S-link leaves no sliver at the pocket wall; it only replaces the move through the band between them, which is cleared anyway. Where no S-link fits (a ring too small for arcs of that radius, as with the last few rings at a pocket's centre), a straight link is used instead. Each ring is traced half a pixel outside its mask's pixels (`skimage.find_contours` at the 0.5 level between inside and outside pixels). Where a region touches the canvas edge, that would put the ring half a pixel off the canvas, so there the ring runs along the edge pixels instead, and the points this makes repeat (at a canvas corner) are dropped. Each branch of the erosion works in its own window: its bounding box with a margin of one pixel. The window shrinks with the rings, so later rings only label, trace and test the pixels still in play. Tracing and labelling visit a window's pixels in the same order as the whole region's, so the rings and their order are the same as on the full region. The level graph labels each level in the window around all of its branches; the material outside it is one piece with the window's border, which no branch reaches.

The seams of all rings in a chain are chosen together, as a shortest path through a layered graph (one layer per ring, one node per candidate seam spaced about a quarter Step-over apart along the ring) minimising the chain's total link cost: an S-link costs its length, and a straight link its length plus a penalty of 8 Step-overs, so a straight link is only used where no S-link fits. A point of ring k+1 lies more than k+1 Step-overs from the region's outside, so every point within one Step-over of it lies more than k Step-overs from the outside, inside ring k's area. From every point of a ring, a link of about one Step-over therefore leads back out to the previous ring, and that link lies inside the pocket. Choosing the seams globally lets the seam line settle on a straight flank of the region, where consecutive rings are about one Step-over apart, instead of drifting into an acute tip, a concave cusp, or a protrusion that the next ring no longer reaches, where the gap is much wider. Every candidate link, S-shaped or straight, is also checked against the region's own mask (sampled along its length at the same 0.5 iso-level `find_contours` traces), and only links that stay inside the region are allowed, so a link can never cut material outside a concave pocket boundary. Consecutive rings of a track are one erosion step apart, so an inside link between them exists in principle; should the check reject every candidate between two rings, the chain is split there, and Stage 6 ordering and linking joins the two pieces like any other pair of chains. Climb/Conventional is decided once per ring, immediately after extraction (reversing every ring's point order for Conventional, the same single reversal rule Contour applies to its own iso-depth contours), before any stitching happens — so neither seam selection nor the choice of Outside-In vs. Inside-Out ever changes a ring's own winding, only which of its points the chain enters and leaves on. Inside-Out's reversal also reverses each S-link, which is then still tangent to both rings. Inside-Out reverses each Outside-In chain — both its ring order and each ring's own point order — the same way Coil's Inside-Out is the exact reversal of its Outside-In leg sequence (see [Coil raster pattern](#coil-raster-pattern) above), and inverts the order the chains are cut in (see Chain order below).

Erosion continues until the mask empties out or, for a region much smaller than one Step-over, after just its own single outermost ring. If an erosion step disconnects the region into two or more pieces (a dumbbell-shaped region whose narrow neck has been fully eroded away), the chain built so far is closed off there and each new piece is chained independently from scratch, rather than attempting to bridge across the former neck — a bridge would have to re-cross material the tool already cleared when the outer rings were cut. **Holes.** A region with holes is treated the way Contour treats hills and craters. The rings of all erosion steps go into the same level graph Contour builds (see [Contour graph ordering](#contour-graph-ordering)), with the shrunk region as air and everything outside it, holes included, as material. Each ring is a node, between one piece of material and one piece of air. A ring follows a ring one step further out when its material contains that ring's material and its air lies inside that ring's air. A ring that is the only one following a ring, which in turn is the only one it follows, continues that ring's track. So the outer boundary and each hole's boundary are separate tracks, and the tool never links from one to another within a chain. A track ends where boundaries meet: two holes' rings, or a hole's ring and the outer one, merge into one ring, which follows both and starts a new track. A track also ends where the region forks: each piece's ring follows the ring before the fork and starts a new track.

**Chain order.** A region's chains follow the level graph. Where a track is split because no inside link exists, each of its chains is cut after the one before it. A track's first chain is cut after the last chain of every track its first ring follows: one where the region forked, several where boundaries merged. A spine with no inside link to any ring (see Spines below) is a chain of its own, cut after the tracks holding the rings of its own erosion step in its piece of the region. Outside-In cuts a chain only once the chains it follows are cut. Inside-Out inverts the graph: a chain is cut only once every chain that follows it is cut. Among the chains that may be cut, the one whose start is nearest the tool goes next. This is the same ordering Contour uses along its contour graph (see [Contour Pipeline](#contour-pipeline) step 5), with each region as a separate graph, so the tool usually finishes one piece of a fork before it moves to the nearest other piece, and separate regions are interleaved wherever that is nearer. A chain is never reversed, since its own direction carries both its winding and its Outside-In or Inside-Out sense. If Avoid cutting air splits a chain into several segments, they are cut in their own order, one after the other, and a chain whose segments were all removed doesn't hold up the chains after it.

**Spines.** A ring cuts everything within the tool radius R of it. The ring one Step-over further in covers the band beyond, as long as it is there. Where it isn't — inside a chain's last ring, in a finger of a ring that the next ring stops short of, or in a small fragment that erosion splits off and that is dropped as a stray — every point more than R inside the ring stays uncut. Measured along its line to the nearest boundary point, a point is exactly its depth minus the ring's depth from the ring. With a Step-over of up to 50 %, a point more than R inside a ring is always more than one Step-over inside it, i.e. within the next ring's area. So only a dropped fragment can leave material standing there, and above 50 % a strip along the region's ridge can, up to the next ring's depth. For example, a 26 mm wide slot cleared with a 12 mm end mill at 80 % Step-over has a 14 mm wide tool-centre area. Its first ring is 7 mm from the centre line and a second ring would need 9.6 mm, so a 2 mm strip along the middle stays standing.

For each ring level, the pixels that neither the ring itself nor the next level's rings reach (to within half a pixel, the precision the rings are traced at) are found. Most points near the next level are recognised as covered along their own line away from the boundary, and only the rest are measured exactly. The medial axis of the region (`skimage.morphology.medial_axis`, with a fixed tie-break seed so results are reproducible) is taken where it passes through those pixels. It is computed on a crop around them, grown by their greatest distance to the region's outside so that every one of them has its exact distance, unless that crop would cover more than half the region: then the whole region's medial axis is computed once and used for every level. A leftover much smaller than its region (a stray fragment, the inside of a last ring) so costs only its own crop, while the crop's edge can shift the thinning by a pixel or so near it. Any of them still farther than R from it adds its nearest medial axis pixel, or, with none in reach, its own deepest point. Where the uncut band thins out towards a spine's ends, its medial axis pixels alternate with ones outside it, so the spine falls apart into short pieces. Pieces at most R apart along the medial axis are joined along it, shortest gaps first and never two pieces already joined, so that they make one walk and one detour instead of one each, and the joins add no loops. Each connected piece of that spine becomes one walk: its pixels are joined into a tree, the walk runs along the tree's longest path and detours out and back along side branches longer than 3 pixels, and the tree is lightly smoothed (its ends fixed) to take out the one-pixel zig-zag of a ridge between two pixel rows.

Each walk is spliced into a ring as a detour: the tool leaves the ring at one vertex, runs out along the spine and back, and returns to the same vertex, joined by one short straight move each way, at the ring vertex and spine point nearest each other with the move staying inside the region. A spine is attached to the next ring in where there is one within two tool radii — the medial axis it follows runs into a cusp of that ring, about one tool radius from the spine's root — and otherwise to the ring it lies inside, which every point of it is within one Step-over of (the inside of a chain's last ring, or a dropped fragment). A ring with several spines simply makes several detours, so no move is longer than two tool radii however many spines there are, and since a detour returns to where it left, the rings' seams are chosen exactly as without spines. Each spine is cut twice, the second time through cleared material. Like rings, spines need no reversal for Inside-Out. Their direction doesn't matter for climb or conventional cutting, since they cut material on both sides.

#### Ramer-Douglas-Peucker simplification

Reduces G-code move count while preserving path shape to within the source's resolution. Implemented iteratively (not recursively) to handle long paths without hitting Python's call-stack limit. Finds the point with the greatest deviation from the current chord; if it exceeds the tolerance, that point is kept and the chord is split there.

Raster Scan, Contour, V-Carving and Pocket use independent lateral and vertical tolerances: one pixel's width (1 / px per mm) in X/Y, and one grey level's depth (Max depth / (grey levels − 1)) in Z. Z is scaled by the ratio of the two before distances are measured, so every dropped point lies within an ellipsoid of those two semi-axes around the simplified path. A coarse canvas therefore can't let the path dip a whole pixel-width below its target depth. The tradeoff is more points on curved surfaces, especially for STL sources, which count as 65536 grey levels. Cutout, whose Z comes from pass depths and tabs rather than the depth map, uses the single one-pixel tolerance in all three axes. Scallop allows a quarter pixel in X/Y and at most 0.02 mm in Z, since on walls its rings lie less than a pixel apart.

#### Geodesic terrain linking

Connects nearby segments with a path that follows the roughing surface, avoiding unnecessary retracts. In Raster, Pocket and Level Clearing a gap counts as nearby when it is shorter than twice the Step-over or the tool diameter, whichever is larger; path ordering treats such gaps as free. A link runs at the depth its pass cuts to, so it removes nothing the pass wouldn't; across lines the pass hasn't cut yet, it cuts a full-width slot for at most one tool diameter, as the first line of a pass does. Implemented as Dijkstra shortest-path on the pixel grid with 8-connected neighbours and 3-D arc-length as the edge cost (√(Δxy² + Δz²)). Falls back to a straight Bresenham line if no path is found within the search margin.

#### Zig-Zag per-region ordering

Within one depth pass, Zig-Zag orders each pocket region's own segments independently and never interleaves two regions' segments in the visiting order: at each step, every not-yet-visited region's own best sweep is computed against the current tool position, and whichever region's resulting entry point is nearest overall is visited next, with the tool position advancing to that region's own last point before the next region is considered. Both this outer region-to-region sequencing and each region's own starting line are unaffected by Cut direction, including Either — a region's entry is always one of its own two extreme lines (e.g. the top-left vs. bottom-right corner's diagonal for a 45° sweep), whichever is nearer, never an arbitrary line partway through it, and (since best entry is recomputed against wherever the tool ends up after the previous region) a given region doesn't always start from the same corner from one pass to the next.

What differs by Cut direction is how a region's *own* lines are swept once entered. Climb and Conventional reuse Raster's own locked-direction oscillating sweep (see [Climb / conventional cut direction](#climb--conventional-cut-direction)), which keeps every line travelling the same physical direction so uncut material stays on one consistent side between lines — the same correctness guarantee it already provides for a single scan area, at the same travel-time cost: consecutive lines can't enter from whichever end is nearer, since that would put material on inconsistent sides across the transition. Either has no such constraint, so each line is instead free to enter from whichever of its own two ends is nearer the tool's position after the previous line — letting the fill alternate side to side (a true zig-zag) instead of returning to the same starting side every line, which is what makes a near-continuous single path through a whole region possible in the first place.

#### Zig-Zag contour linking

Pocket's Zig-Zag scan direction (see [Pocket Pipeline](#pocket-pipeline) step 6) bridges a short gap between two segments by walking a sub-arc of the pocket region's own boundary contour instead of the geodesic search above, whenever that's possible: each region's un-eroded boundary ring(s) — one outer ring, plus one per interior hole/island — are extracted once via `skimage.find_contours` during infill generation (step 3), the same sub-pixel marching-squares technique Onion Skin uses for its own rings. Since every Zig-Zag segment already starts and ends on its region's boundary by construction, bridging a gap is a matter of finding both endpoints on that same ring (snapping each to its nearest ring vertex, within a couple of pixels) and extracting the shorter-arc-length sub-path between them, walking whichever of the ring's two directions is shorter. Every point on that sub-path is itself one of the ring's own vertices, so the resulting link can never leave the region regardless of how concave its boundary is — the same walk correctly threads a scan line's own concave notch (where the notch splits one raster line into two or more segments) without needing any special-casing for that case, since going around the notch along the ring is exactly what "walk the boundary" already means there. If the two endpoints don't resolve to the same ring — the gap crosses between two different pocket regions, or between one region's outer boundary and an interior hole/island — this falls back to the geodesic search above unchanged.

#### Bresenham line rasterisation

Classic integer-arithmetic line drawing, used as the geodesic-link fallback and for other pixel-grid operations.

#### Contour lateral pruning

For each contour level, a distance transform to committed deeper-level cuts identifies redundant segments. A segment stays when pruning it would leave more than Max step-down between the level above and the committed cut below. A breakeven calculation (retract/plunge overhead vs. time saved by skipping) determines whether short pruned runs should be restored before the contour is split into segments.

#### Contour graph ordering

At each level, the surface splits into material (shallower than the level) and air (deeper), each divided into 8-connected components. Every contour runs between one material component and one air component; such a pair is a node of the graph. Going one level deeper, material only grows and air only shrinks, so each material component lies inside one material component of the next level, and each air component inside one air component of the level above. A node must be cut before a node one level deeper when its material lies inside the deeper node's material and the deeper node's air lies inside its air. The material condition tells separate hills apart, the air condition separate craters, and a central peak inside a crater stays independent of the crater's wall. Two hills merging below a saddle give the merged node two parents; a crater floor splitting into two pits gives a node two children. On a vertical wall, where the contours of several levels coincide, the same pixels carry every level's labels, so those contours are joined level by level too. 8-connectivity can only merge components, so a borderline case only adds precedence, never removes it.

Pieces of a contour — after lateral or air pruning, clipping to the V-carving mask, or at the canvas edge — need no closed loop: each piece takes the node most of its points lie between, from the labels of the pixels around them. A node whose pieces were all pruned stays in the graph, so the order still passes through it.

#### CDF adaptive level spacing

Extracts the empirical depth distribution of the accessibility map and places contour levels at quantile boundaries. This concentrates passes in depth ranges with many pixels and avoids passes in sparse gray ranges, except for the levels added to keep the spacing within Max step-down. Gaps below the deepest point of the surface stay unfilled, as they hold no contours.

#### Medial axis / Voronoi skeleton

The medial axis (`skimage.morphology.medial_axis`) is the set of centres of all maximal inscribed circles in the mask — the standard definition of a shape's skeleton. Its ties are broken in a fixed order, so the same mask always gives the same skeleton and the same toolpath. The Voronoi variant builds the Voronoi diagram of the mask boundary contours and discards ridges with a small opening angle (those arise from closely-spaced same-side boundary points and are not genuine centrelines). The result is geometrically smoother for curved or flowing features.

#### Cutting load simulation

The 3D path colours Cutting load and Wall contact come from moving the tool along the feed moves (cuts, ramp-ins, plunges, back-offs, exactly as the G-code has them) over a height map of the material.

1. **Material map.** The map starts as the previous step's result, or as uncut stock. It has its own grid: a whole multiple of the canvas resolution that gives the tool radius at least 15 pixels and the deflection at least 2, covering the path only. Above 100 megapixels or 150 pixels per tool radius the grid gets coarser, and the deflection is raised to 2 pixels; the colour bar shows the value used. Tool positions are not rounded to pixels.
2. **Load.** At steps of one pixel the tool's shape is subtracted from the map. The volume removed per mm of travel is a cross-section in mm². It equals R · Σ a_p · cos α · Δα over the engaged part of the circumference, the usual proxy for cutting force. It is averaged over a third of the tool radius, because single pixels are noisy.
3. **Wall contact.** At each position, the volume that a tool widened by the deflection would cut out of the material around it is added up. The material just ahead is about to be cut and is no wall, so this is measured once the tool has moved on by √((R + δ)² − R²), about 0.8 mm for a 6 mm tool and 0.1 mm deflection: the distance after which it has cleared everything in front of the widened tool on a straight path. What still stands is a wall at that moment, even if the step removes it later: the side walls, the uncut strip beside a pass, or the wall a path stops at or turns away from.

Limits: the tool itself is taken as rigid, so Wall contact shows where bending would matter, not how much force results. Chip packing, chatter and flute length are not modelled. Walls left by the previous step are accurate to about one canvas pixel. A plunge has a wall all around it, so its contact can exceed the colour scale, which follows the cuts. Ball and V-Bit tools always touch the groove they cut, so their contact never falls to zero. A plunge loads the tool along its axis and compares only roughly with a sideways cut.

#### Adaptive feed

The [Adaptive feed](#step--dress-up) dress-up turns the simulated load into a share of the cutting feed along the path, one value per 0.25 mm:

1. **Load.** Share = limit / load where the load at the cutting feed is above the limit, rounded down to a multiple of 10 %. Up to 5 % above the limit is accepted, since the simulation itself scatters by that much.
2. **Wall hits.** From the slow-down distance before each hit until the contact has halved, at most 3 mm after it. A slow-down never reaches back across a rapid.
3. **Ramps.** A ramp-in runs at the lower of this feed and its Ramp feed rate.
4. **Braking.** Every reduced feed starts earlier by (v² − v_low²) / 2a, with a the acceleration from [Settings](#file-menu), so the tool is slow in time whether or not the controller looks ahead.
5. **Tidying.** Faster stretches shorter than 1 mm take the higher of the feeds next to them.

G-code moves are split where the feed changes; the run-time estimate includes it. Limits: a lower feed reduces force and bending, but not the engagement or the depth of cut, and force falls less than in proportion to the feed. A very low feed makes the edge rub and heat up. The feed is never raised, and the rule for wall hits was tuned with end mills.

#### G-code generation

Iterates over the ordered segments. Consecutive segments whose endpoints touch are joined as G1 feed moves. Gaps trigger a retract (G0 to safe height), a rapid to the next entry XY position, and a plunge (G1 to entry Z). Three optional per-step dress-ups (see [Step / Dress-up](#step--dress-up), off by default) modify this base behaviour without changing the underlying cut geometry:

- **Ramp-in** replaces the plunge below the ramp start Z (default: the stock surface, z = 0), and within the max ramp depth of the entry Z when one is set, with a zig-zag that retraces the upcoming cut path's own footprint; any travel above that stays a plain vertical plunge. If the path itself starts with a near-vertical plunge, the zig-zag targets that plunge's bottom and is followed by a move back up to the path's start, so the path's own moves stay unchanged.
- **Back off before retract** inserts a short move away from the wall just cut, immediately before each retract. It retraces the just-cut path's XY footprint backwards (across as many prior moves as needed to cover the distance), emitted as G1 X/Y/Z moves whose Z rises at 45° but is never lower than the path's own Z at that XY — so every waypoint sits directly above a position the tool already occupied.
- **Arc-round rapid corners** replaces the retract → traverse → plunge rapid's two sharp 90° corners with tangent arcs sized to the available clearance (never exceeding the safe height), so both corners always share one radius. The arc's waypoints are emitted as G1 moves at its own configured feed (rather than G0), since G0 doesn't guarantee coordinated linear interpolation between waypoints on every controller — G1 is what makes the polyline actually trace the intended arc instead of a per-axis independent rapid.

The **Tabs** dress-up isn't part of this stage at all — it modifies the cut geometry itself, earlier in the Cutout pipeline (see [Cutout Pipeline](#cutout-pipeline)), so by the time G-code generation runs, a tab is already just an ordinary Z change baked into the segments like any other.

The preamble and postamble are injected verbatim. A comment header records tool profile, work area dimensions, estimated run time, cut distance, and rapid distance. Vertical descents (plunges, and same-XY descending moves inside a cut) use the step's Plunge rate when it is > 0. When a step's Spindle speed is > 0 and differs from the last speed emitted in the file, its body starts with `S<rpm>` and, if the spin-up dwell is > 0, `G4 P<seconds>`; the run-time estimate includes both the plunge rate and the dwell.

---

## License

[GPL v3](LICENSE) — any distributed modifications must remain open source under the same license.
