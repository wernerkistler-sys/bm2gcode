# Avoiding load peaks in CNC roughing

Dec 29, 2026 · @Werner

## Summary

End mills break when peak or cyclic bending loads exceed what the tool and its clamp can take. A 6 mm HSS end mill roughing hardwood broke three times: twice in a ramp and once at the dead end of a slot that narrowed to tool width. The slot failure’s break surface, a narrow fatigue ring around the shank just inside the collet, shows rotating-bending fatigue at high load. The sustained side load of the full-width slot drove the cycles, and fretting at the collet’s front edge started the cracks.

Two complementary CAM approaches keep these peaks down:

1. **Adapt the toolpath** so the tool never meets more material than planned (adaptive or trochoidal clearing, corner treatment, special handling of narrow regions, safe linking).
2. **Adapt the feed rate** along an existing path, from a simulation of the material the tool actually meets (engagement-based feed scheduling).

The toolpath approach removes the cause, and the feed approach limits the damage where the path can’t avoid a spike. A third group of measures supports both: depth per pass, wall stock, ramp settings, chip clearing and machine setup. Where the geometry forces full engagement (a slot exactly as wide as the tool), only depth, feed, linking and tool choice help.

## Where load peaks come from

Most peaks happen where the engagement or the chip situation changes abruptly. Normal cutting loads at the settings used were well below what snaps a 6 mm bit.

| Situation | What happens | Typical sign |
| --- | --- | --- |
| Dead end of a slot wider than the tool, or narrowing toward the end | Engagement jumps as the end wall adds to the side walls, or rises toward 180° as the slot narrows. In a constant tool-width slot it stays 180° to the end, with no geometric spike there | Break at the end of the slot or at the U-turn |
| Slot exactly tool width | Full 180° engagement, no room to deflect, chips can only leave up the flutes | Screeching, breaks in slots |
| Concave corners and narrowing regions in offset clearing | Effective stepover grows, up to a full slot | Spikes at corners even with a smooth path |
| Reversal in a slot of tool width | The bit travels back fully engaged, recutting walls left inward by deflection and dragging chips. The flip in deflection itself builds up gradually and is not a spike | Rubbing and recut marks on the walls |
| Walls left inward by deflection | The next pass cuts more than planned or rubs a wall | Unexpected wall contact |
| Steep ramp (over about 10–15°) | Nearly a plunge: high axial thrust on an end face not built for drilling, combined with full-width side load | Breaks during ramp entry |
| Ramp at plunge feed | Chip load too thin (for example 0.0125 mm per tooth); edges rub | Screeching, heat |
| Chip packing in closed slots | Chips recut and jam; force can spike within one turn | Burnt, packed flutes |
| Chatter from long stickout | Fatigue cracks grow until the next spike breaks the bit | Screeching; a smooth flat area on the break surface |

HSS adds to the risk: it is about a third as stiff as carbide, softens above about 550–600 °C and dulls quickly in hardwood. A 28 mm stickout (almost 5 × D) makes deflection and chatter worse, because stiffness falls with the cube of the length. The clamp is the other weak point: the bending moment is largest at the collet face, and micro-slip between shank and collet at its front edge (fretting) can lower fatigue strength by half or more.

## Approach 1: adapting the toolpath

Shaping the path so engagement stays bounded removes the cause of most spikes. Offset (contour-parallel) clearing is the weak point: it offsets the boundary and cuts whatever material is there, so engagement grows in corners and where regions narrow.

### Adaptive clearing

Adaptive clearing generates each move against a model of the remaining material, so engagement never exceeds a set limit, typically 10–25% of D as stepover. For a rectangular pocket the pattern is:

1. A helical entry opens a hole wider than the tool.
2. A spiral grows outward with constant stepover until it reaches the long walls.
3. C-shaped arcs, each shifted by the stepover, advance toward both ends, with links back through cleared space.
4. The ends and corners are cleared gradually from the side, never in one heavy move.

Because the side load is small, the depth per pass can be much larger, often 1–3 × D, using the whole flute length. The path is longer, and generating it is significantly harder: it needs a robust material model, a search for the next move and recut-free linking. FreeCAD’s Adaptive operation is an open-source implementation worth studying.

### Limits of adaptive clearing

- **A slot exactly as wide as the tool:** no path can reduce engagement below 180°. Adaptive falls back to plain slotting.
- **Slots of about 1.3–1.5 × D or wider:** trochoidal loops work. The tool never reverses at a dead end, chips escape during the empty part of each loop, and deflection is smaller.
- **Narrow pockets (2–3 × D):** loops have a radius of only about 0.5 × D and much of each loop cuts air. A center slot at reduced depth followed by limited side passes is often nearly as safe and faster.
- **Deflection:** the material model assumes a perfectly stiff tool. Walls left inward by deflection are unknown to it.

### Simpler toolpath changes

- **Narrow-region detection:** find areas narrower than about 1.3 × D (or D + 2 × stepover), for example with the medial axis. Cut them as slots with their own depth and feed, or with a smaller tool.
- **Concave corners of offset loops:** round them, or insert small corner or trochoidal loops so the stepover doesn’t grow there.
- **Leftover slivers:** after each loop, check the material model for small islands and remove them deliberately before the next loop hits them at full feed.
- **Linking:** at a dead end of tool width, retract right after the stop, reposition and ramp in again. Feed drops to zero at the dead end either way, and the bit’s springback into the end wall is a small, decaying load. What the retract avoids is the loaded travel back through a slot with no clearance: recutting walls left inward by deflection, dragging chips, and rubbing while accelerating from standstill. Avoid dwelling at the stop. In slots wider than the tool, reversing is much less critical.

### Sloped walls

Roughing still runs in Z levels, but with draft each level is narrower than the one above. A pocket 3 × D wide at the top can be slot-like near the bottom.

- Run narrow-region detection **on every level**.
- Compute each level’s boundary at the bottom of its slab, the narrowest point, so the tool’s flank doesn’t cut into the slope above.
- Upper-level walls are outside the current tool position and don’t touch it. The load moves to finishing instead.
- Reduce the staircase with intermediate levels (step-up), leave stock measured perpendicular to the wall, and finish with a ball-end or tapered ball-end.
- For finishing, combine waterline on steep areas (above about 40–50°) with parallel finishing on shallow ones, with a few degrees of overlap. True scallop (constant-cusp) finishing gives an even layer everywhere but is much harder to build.
- Where the bottom gets narrower than about 1.5 × D, use a smaller tool (rest machining).

## Approach 2: adapting the feed rate

Engagement-based feed scheduling analyzes an existing path and slows the feed wherever the simulated load rises. It is far simpler than adaptive clearing, because it only analyzes a path instead of generating one.

### Simulate the material along the path

Keep a height map of the remaining material at about 0.02–0.05 mm per pixel. For 3-axis roughing it is exact, because there are no overhangs, and it covers the current level and all walls above it in one model. Separate 2D layers per level (polygons, for example with Clipper2) are simpler but miss contact with walls from earlier levels. Walk the path in steps no larger than the feed per tooth (or about 0.1 mm). At each step, find which part of the tool’s circumference touches material, then subtract the tool’s footprint.

### Use a force proxy

With α the angle of a circumference point measured from the feed direction, the chip thickness there is about fz · cos α for |α| ≤ 90°. Summing over the engaged arc gives a quantity proportional to cutting force:

```latex
P(s) = a_p \, f_z \sum_{|\alpha| \le 90^\circ} \cos\alpha \, \Delta\alpha
```

Half engagement (ae = R) gives P = ap · fz, and a full slot gives P = 2 · ap · fz. Corners and narrowing slot ends need no special cases.

Engaged material at |α| > 90° means the back of the tool is touching material, so flag it as rubbing. Checking contact with a slightly larger radius (R + 0.1 mm) also flags places where deflection and springback will make the tool rub a wall.

### Include walls above the current depth

When the tool runs along a wall left by an earlier level, the flutes above the current depth touch that wall too. If the wall is slightly inward, the tool suddenly cuts a strip of it up to its full height, so the engaged depth and the load jump. A per-level 2D model can’t see this.

With the height map, the engaged height at each angle is the material’s top minus the tool’s bottom, limited to the flute length. Weight the force proxy by it:

```latex
P(s) = f_z \sum_{|\alpha| \le 90^\circ} a_p(\alpha) \cos\alpha \, \Delta\alpha
```

Ideal walls from earlier levels are exactly tangent to the tool, so the ideal model reports no contact although any deflection causes rubbing or recutting. Climb cutting makes this worse, because it pushes the tool away from the wall and leaves upper walls inward. Run the R + δ contact check against the height map: material above the current depth within δ of the tool’s edge counts as likely contact, weighted by its height. Choose δ at least as large as the expected deflection, which can be estimated from P(s) and a measured stiffness of the setup.

The same check covers helical and ramp entries near walls, and travel back through a slot of tool width.

### Schedule the feed

```python
P_ref = ap_nom * fz_nom * 1.0          # e.g. calibrated to ae = R
f = f_nom * min(1.0, P_ref / P(s))     # slow down where load rises
f = min(f, f_max)                       # optional chip-thinning speedup
if f / (rpm * z) < fz_min:              # would rub (fz_min about 0.02-0.03 mm)
    flag(s, "reduce depth here instead of feed")
```

Then run a backward pass over the profile so the machine slows down before the spike, with a the machine’s acceleration:

```latex
f(s) \le \sqrt{f(s+\Delta s)^2 + 2\,a\,\Delta s}
```

Whether the controller brakes ahead of a lower F in a later block depends on its planner. Splitting segments and emitting the lower F one braking distance early works either way.

On inside arcs, scale the feed as f\_center = f · R\_path / (R\_path + r), because the cutting edge travels farther than the tool center.

### Limits of feed reduction

- **Force doesn’t fall in proportion to feed.** Part of it comes from rubbing, so deep feed cuts lead to rubbing and heat, which HSS handles badly.
- **Engagement is unchanged.** At 180° or more, chips still can’t escape and the bit still can’t deflect. In a constant tool-width slot, engagement is 180° right to the end, so scheduling lowers the feed for the whole slot but finds no spike to brake for at the end. The remaining risks there are fatigue from chatter, chip packing and rubbing during deceleration.
- **Depth is unchanged.** A full-depth slot-like cut stays one.
- **Geometric corner slowdown is not enough.** Spikes come from the material (narrowing regions, slivers, slot ends), and a smooth path can still hit 180° engagement.

### Validate against a known break

Run the simulator on the path that broke the bit and plot P(s) and the back-contact flag. A spike or warning at the break point confirms a geometric cause. If nothing shows there, the cause is more likely dynamic (chatter or deflection).

## Supporting measures

These measures work alongside both approaches and are the only levers where the geometry forces full engagement.

- **Depth per pass in slot zones:** cap it separately where engagement is about 150° or more, at about 0.25–0.5 × D for a long-stickout HSS bit. Insert extra sub-levels only in those regions.
- **Wall stock:** leave 0.2–0.5 mm on all walls while roughing and remove it in a separate finishing pass. Deflection on one level then can’t put a wall in the way of the next. Leave slightly more wall stock on each lower level than on the one above, for example 0.05–0.1 mm more per level, so the tool always has clearance to walls above the current depth. The finishing pass removes the small stepped stock evenly.
- **Clearance check:** keep a small gap (R + δ) between the path and every existing wall.
- **Ramp angle:** start at 3–5° and raise it a few degrees at a time if the ramp stays quiet. Above about 10–15° the bit is close to plunging. Make sure the CAM measures the angle from horizontal.
- **Ramp feed:** set it to about 60–80% of the cutting feed and keep the chip load at about 0.03–0.04 mm per tooth or more. Check the F value on ramp moves in the G-code.
- **Plunging:** use a drill or plunge-capable bit, a starter hole, or peck-plunging instead of plunging with an end mill.
- **Chip clearing:** blow air or use vacuum, aimed into slot ends.
- **Tool choice:** 2-flute, center-cutting, high-helix bits; bits sold for aluminium suit wood well. Carbide upcut bits for wood stay sharp longer and deflect much less than HSS.
- **Setup:** keep stickout as short as possible (when it can’t be shortened, take shallower passes rather than lowering RPM), check runout at the shank and the tip, and clamp the workpiece close to the cut.
- **Clamping:** use a new, good-quality collet of exactly the shank size, clean the taper, collet and nut, insert the shank at least about two-thirds of the collet length (flutes outside), and tighten the nut to the manufacturer's torque. A worn, bell-mouthed collet grips only further in and lets the shank pivot on its front edge. Where possible, use a tool whose shank is larger than its cutter: an 8 mm shank lowers the bending stress at the clamp to about 42% of a 6 mm one, since stress scales with the cube of the diameter.
- **Diagnostics:** a smooth, often shiny zone beside a rough grey one on the break surface indicates fatigue: the crack grew slowly and its faces rubbed each cycle, then the rest broke at once by overload. A narrow ring all around the edge means rotating bending at high load, with cracks starting around the whole circumference. A flat break points to bending, a 45° or spiral one to torsion. A break in the shank inside the collet points to the clamp; look for dark or polished fretting bands on the shank. Blueing indicates heat; packed, burnt flutes indicate chip packing.

## Implementation roadmap

The first three steps should prevent breaks like the slot-end failure. Adaptive clearing mainly adds speed and tool life on top.

1. **Engagement simulation with feed scheduling:** height-map material model, force proxy P(s) weighted by engaged height (including walls above the current depth), feed scaling with a minimum chip load, inside-arc correction, braking-distance pass, back-contact and R + δ flags. Validate on the path that broke the bit.
2. **Slot zones:** detect regions narrower than about 1.3 × D on every level, cap their depth with extra sub-levels and set their own feed.
3. **Linking and wall stock:** retract right after the stop at a dead end of tool width instead of travelling back through the slot (a minor safeguard against recutting and chip drag), and leave 0.2–0.5 mm on walls for a separate finishing pass.
4. **Path improvements in offset clearing:** rounded concave corners or corner loops, and removal of leftover slivers.
5. **Full adaptive clearing:** constant-engagement path generation against the material model, with trochoidal handling of slots wider than about 1.3–1.5 × D.
6. **Finishing for sloped walls:** intermediate levels, stock measured perpendicular to the wall, and a steep-and-shallow combination of waterline and parallel finishing; scallop finishing later if needed.

## Reference: starting values and formulas

These values are starting points for a 6 mm 2-flute bit in hardwood on a hobby or mid-size router. Adjust them to the machine’s rigidity.

| Parameter | HSS | Carbide upcut |
| --- | --- | --- |
| Spindle speed | 10,000–14,000 RPM | about 18,000 RPM |
| Chip load | 0.04–0.06 mm per tooth | 0.05–0.08 mm per tooth |
| Depth per pass, side cuts | 1.5–2 mm | up to about 3 mm (0.5 × D) |
| Depth per pass, full-width slot | 1–1.5 mm | about 1.5–2 mm |
| Ramp angle | 2–3° | 3–5°, up to 10° on a rigid machine |
| Ramp feed | 60–80% of cutting feed | 60–80% of cutting feed |
| Wall stock for finishing | 0.2–0.5 mm | 0.2–0.5 mm |

Feed from chip load, with z the number of flutes:

```latex
f = n \cdot z \cdot f_z
```

Ramp length for a depth per pass ap at angle θ (3 mm at 3° needs about 57 mm):

```latex
L = \frac{a_p}{\tan\theta}
```

Vertical component of the ramp feed (800 mm/min at 3° gives about 42 mm/min downward):

```latex
v_z = f \cdot \sin\theta
```

Cusp height of a ball-end mill with radius r at stepover s:

```latex
h = r - \sqrt{r^2 - (s/2)^2} \approx \frac{s^2}{8r}
```
