"""(42) add. 9 figure: closed front image (as given to the VLM) with the handle (true) and the points from Molmo / Qwen / random. Two real H9 states."""
import json, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
K = "../../results/k42"
def font(s, b=False): return ImageFont.truetype(FB if b else F, s)
pts = {r["id"]: r for r in json.load(open(f"{K}/h9/points.json"))["rows"]}
an = {r["id"]: r for r in json.load(open(f"{K}/h9/analysis.json"))["rows"]}
COL = dict(molmo=(14, 110, 116), qwen3b=(200, 120, 20), random=(150, 60, 150))
NAME = dict(molmo="Molmo", qwen3b="Qwen-3B", random="random")
S = 4
def panel(lab, k, title):
    rid = f"T1_{lab}_{lab}_{k:03d}_closed"; base = f"{K}/img/h9/closed/{lab}_{k:03d}_closed"
    im = Image.open(base + "_agentview.png").convert("RGB"); h = np.load(base + "_handles.npz")[lab]
    x0, y0, x1, y1 = 0, 40, 150, 210  # crop around the two microwaves
    big = im.crop((x0, y0, x1, y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.NEAREST)
    D = ImageDraw.Draw(big)
    m = np.kron(h[y0:y1, x0:x1].astype(np.uint8), np.ones((S, S), np.uint8)).astype(bool)
    inner = m.copy()
    for dy in (-3, 3):
        inner &= np.roll(m, dy, 0)
    for dx in (-3, 3):
        inner &= np.roll(m, dx, 1)
    edge = m & ~inner
    arr = np.array(big); arr[edge] = (230, 40, 40); big = Image.fromarray(arr); D = ImageDraw.Draw(big)
    for c in ["random", "qwen3b", "molmo"]:
        fc, fr = pts[rid]["points"][c]; X, Y = (fc - x0) * S, (fr - y0) * S
        if not (0 <= X < big.width and 0 <= Y < big.height):
            X, Y = min(max(X, 14), big.width - 14), min(max(Y, 14), big.height - 14)
            D.text((X + 16, Y - 10), "(outside the crop)", font=font(18), fill=COL[c])
        D.ellipse([X - 11, Y - 11, X + 11, Y + 11], outline=COL[c], width=5)
        D.line([X - 16, Y, X + 16, Y], fill=COL[c], width=2); D.line([X, Y - 16, X, Y + 16], fill=COL[c], width=2)
    W = big.width + 40; out = Image.new("RGB", (W, big.height + 130), (246, 247, 248)); out.paste(big, (0, 50))
    D2 = ImageDraw.Draw(out); D2.text((0, 6), title, font=font(26, True), fill=(27, 36, 48))
    r = an[rid]; e = lambda c: r[f"S_{c}_err_m"] * 100
    yes = lambda b: "opened" if b else "not opened"
    D2.text((0, big.height + 58), f"Molmo point: 3D error {e('molmo'):.1f} cm", font=font(22, True), fill=COL["molmo"])
    D2.text((0, big.height + 90), f"script only: {yes(r['S_molmo'])} · handed to pi0.5: {yes(r['H_molmo'])}", font=font(22), fill=(27, 36, 48))
    return out
a = panel("lower", 1, "Mug in the lower microwave"); b = panel("upper", 11, "Mug in the upper microwave")
leg_h = 50; W = a.width + b.width + 60
fig = Image.new("RGB", (W, a.height + leg_h), (246, 247, 248)); fig.paste(a, (0, 0)); fig.paste(b, (a.width + 60, 0))
D = ImageDraw.Draw(fig); x = 0; y = a.height + 10
for lab, col in [("true handle", (230, 40, 40))] + [(NAME[c], COL[c]) for c in ["molmo", "qwen3b", "random"]]:
    D.ellipse([x, y + 6, x + 22, y + 28], outline=col, width=5); D.text((x + 32, y + 2), lab, font=font(24), fill=(27, 36, 48)); x += 70 + int(D.textlength(lab, font=font(24)))
fig.save("../h9_points.png"); print(fig.size)
