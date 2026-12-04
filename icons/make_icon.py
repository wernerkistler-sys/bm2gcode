"""Draws the bm2gcode app icon: a wood block being relief-carved by an end mill
along a raster toolpath. Writes bm2gcode.png (1024 px), bm2gcode_<size>.png and
bm2gcode.ico next to this script. Needs numpy and Pillow."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
S = 1024; out = os.path.dirname(os.path.abspath(__file__))
y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S

# Relief heightmap: dome with a ridge ring and a central boss.
cx, cy = 0.47, 0.60
r = np.hypot(x - cx, (y - cy) * 1.1)
h = np.clip(1 - (r / 0.34) ** 2, 0, None) ** 0.7
h += 0.45 * np.exp(-((r - 0.22) / 0.035) ** 2)
h += 0.5 * np.exp(-(r / 0.07) ** 2)
h *= 0.9
gy, gx = np.gradient(h * 90)
n = np.sqrt(gx**2 + gy**2 + 1)
L = np.array([-0.6, -0.6, 0.53]); L /= np.linalg.norm(L)
shade = np.clip((-gx*L[0] - gy*L[1] + L[2]) / n, 0, 1)
grain = 0.5 + 0.5*np.sin(y*120 + 5*np.sin(x*6))
lo = np.array([110, 62, 28]); hi = np.array([250, 205, 145])
carved = lo + (hi - lo) * (0.1 + 0.95*shade)[..., None] ** 1.3 * (0.95 + 0.05*grain[..., None])
raw = np.array([214, 168, 110]) * (0.93 + 0.07*grain[..., None])

top_lim = 0.43  # passes below this y are carved
cut = (y > top_lim)[..., None]
rgb = np.where(cut, carved, raw)
# step edge where carving meets raw stock
edge = (np.abs(y - top_lim) < 0.006)[..., None]
rgb = np.where(edge, np.array([90, 50, 22]), rgb)

img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([16, 16, S-16, S-16], 210, fill=255)
img.paste(Image.new("RGBA", (S, S), (28, 38, 50, 255)), (0, 0), mask)
B = [112, 250, 912, 912]  # wood block
sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(sh).rounded_rectangle([B[0]+14, B[1]+28, B[2]+14, B[3]+28], 60, fill=(0, 0, 0, 160))
img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(20)))
wmask = Image.new("L", (S, S), 0)
ImageDraw.Draw(wmask).rounded_rectangle(B, 60, fill=255)
img.paste(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA"), (0, 0), wmask)

# Raster scan lines over the carved area, lifted by the relief height.
ov = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
pitch = 58; rows = np.arange(B[3] - 36, top_lim*S + 50, -pitch)
xs = np.arange(B[0] + 30, B[2] - 29, 4)
path = []
for i, yy in enumerate(rows):
    line = [(px, yy - 38*h[min(int(yy), S-1), px]) for px in xs]
    path += line if i % 2 == 0 else line[::-1]
ey = top_lim*S + 16
path += [(path[-1][0], ey), (300 + 48, ey)]
d.line(path, fill=(0, 220, 255, 255), width=11, joint="curve")
img.alpha_composite(ov)

# End mill at the end of the last pass, cutting the step edge: a shank
# entering from the top edge, a chamfer and a two-flute helical cutter, each
# shaded as a lit metal solid of revolution.
tx, ty = 300, int(top_lim*S) + 14
SH_B, CUT_T = ty - 172, ty - 156         # shank bottom, cutter top
R_SH, R_CUT = 38, 47

def radius(yy):
    if yy < SH_B: return R_SH
    if yy < CUT_T: return R_SH + (R_CUT - R_SH) * (yy - SH_B) / (CUT_T - SH_B)
    if yy <= ty:  # cutter with slightly rounded corners at the end
        return R_CUT - max(0.0, 7 - np.sqrt(max(0.0, 49 - (yy - (ty - 7))**2))) if yy > ty - 7 else R_CUT
    return 0.0

H = np.arange(S, dtype=np.float32)
Rr = np.array([radius(v) for v in H], np.float32)[:, None]
X = H[None, :] - tx
cov = np.clip(Rr - np.abs(X) + 0.5, 0, 1) * (Rr > 0) * (np.array(mask) / 255.0)
u = np.clip(X / np.maximum(Rr, 1), -1, 1)
th = np.arcsin(u)
light = np.array([-0.55, 0.83])  # (x, z) direction of the light
diff = np.clip(light[0]*np.sin(th) + light[1]*np.cos(th), 0, 1)
spec = np.exp(-((u + 0.42) / 0.10) ** 2)
yy = H[:, None] * np.ones((1, S), np.float32)

steel = np.array([176, 186, 198], np.float32)
carbide = np.array([150, 158, 170], np.float32)
col = np.zeros((S, S, 3), np.float32)
k = np.zeros((S, S), np.float32)          # specular strength per region

shank = yy < CUT_T
col[shank] = steel * (0.3 + 0.75*diff[shank][:, None]); k[shank] = 1.0

cutter = (yy >= CUT_T) & (yy <= ty)
pitch = 104.0
f = np.mod(th / np.pi + (yy - CUT_T) / pitch, 0.5) * 2      # two flutes
groove = f < 0.40
g = f / 0.40                                                 # 0 at the cutting edge
groove_shade = 0.18 + 0.5 * g * (0.5 + 0.5*diff)             # concave: dark by the edge
land_shade = 0.32 + 0.72 * diff
sh = np.where(groove, groove_shade, land_shade)
col[cutter] = carbide * sh[cutter][:, None]
k[cutter] = np.where(groove[cutter], 0.15, 0.9)
cut_edge = cutter & (f >= 0.40) & (f < 0.47)                 # honed cutting edge
col[cut_edge] = np.minimum(col[cut_edge] * 1.35 + 40, 255)
endface = cutter & (yy > ty - 5)
col[endface] *= 0.75
col += (k * spec * 90)[..., None]

tool = np.dstack([np.clip(col, 0, 255), cov * 255]).astype(np.uint8)
tool_img = Image.fromarray(tool, "RGBA")

# Soft shadow of the tool on the stock, then the tool itself.
shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
sa = Image.fromarray((cov * 110).astype(np.uint8), "L")
shadow.putalpha(sa)
shadow = shadow.transform((S, S), Image.AFFINE, (1, 0, -26, 0, 1, -22)).filter(ImageFilter.GaussianBlur(14))
smask = Image.new("L", (S, S), 0); ImageDraw.Draw(smask).rounded_rectangle(B, 60, fill=255)
shadow.putalpha(Image.fromarray(np.minimum(np.array(shadow.getchannel("A")), np.array(smask))))
img.alpha_composite(shadow)
img.alpha_composite(tool_img)

img.save(f"{out}/bm2gcode.png")
for s in (256, 128, 64, 48, 32, 16):
    img.resize((s, s), Image.LANCZOS).save(f"{out}/bm2gcode_{s}.png")
img.resize((256, 256), Image.LANCZOS).save(f"{out}/bm2gcode.ico",
    sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
