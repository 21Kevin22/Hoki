"""Architecture figure of the unified system (PREREG (83)/(85): plan (1) + search flow + safety layer, frozen pi0.5).
python figures/make_fig_unified_arch.py <frames dir> <out stem>   -> <out>.pdf (vector) and <out>.png (300 dpi)
Thumbnails: own G78 state 960201 (results/demo78e2e, not an official init state): frame 0 front/wrist (target hidden),
355 (middle drawer open, empty), 940 (top drawer open, target visible)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

FR, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "mathtext.fontset": "dejavusans"})

C = dict(frozen="#2b6cb0", frozen_f="#e6f0fb", train="#c05621", train_f="#fdeee2", plan="#6b46c1", plan_f="#f1ecfb",
         safe="#c53030", safe_f="#fdecec", script="#718096", script_f="#f4f5f7", ink="#1a202c", mut="#4a5568")

W, H = 7.2, 3.55
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W * 100); ax.set_ylim(0, H * 100); ax.axis("off")


def box(x, y, w, h, kind, title=None, lines=(), dashed=False, tsize=7.2, lsize=6.3, r=6, lw=0.9, align="center", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", lw=lw, ec=C[kind],
                                fc=C[kind + "_f"], ls=(0, (3, 2)) if dashed else "-", zorder=z))
    n = len(lines) + (1 if title else 0)
    step = 10.5
    y0 = y + h / 2 + (n - 1) * step / 2
    xx, ha = (x + w / 2, "center") if align == "center" else (x + 6, "left")
    if title:
        ax.text(xx, y0, title, ha=ha, va="center", fontsize=tsize, fontweight="bold", color=C[kind] if kind != "script" else C["ink"], zorder=3)
        y0 -= step
    for s in lines:
        ax.text(xx, y0, s, ha=ha, va="center", fontsize=lsize, color=C["ink"], zorder=3)
        y0 -= step


def arrow(p, q, label=None, lp=None, color=None, ls="-", cs="arc3", lc=None, fs=6.3, bold=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color or C["mut"], ls=ls,
                                 connectionstyle=cs, zorder=1.5, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*(lp or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)), label, fontsize=fs, color=lc or C["mut"], ha="center",
                va="center", fontweight="bold" if bold else "normal", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.6))


def thumb(path, x, y, s, label=None, ec="#a0aec0"):
    im = Image.open(path).convert("RGB")
    ax.imshow(im, extent=(x, x + s, y, y + s), zorder=2)
    ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="square,pad=0", lw=0.6, ec=ec, fc="none", zorder=3))
    if label:
        ax.text(x + s / 2, y - 6, label, ha="center", va="top", fontsize=5.8, color=C["mut"])


def poly(pts, color=None, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color or C["mut"], lw=0.9, ls=ls, zorder=1.5, solid_capstyle="butt")


# ---------------- inputs ----------------
ax.text(10, 336, "Observation $o_t$", fontsize=7.2, fontweight="bold", color=C["ink"], va="center")
thumb(f"{FR}/wrist_0.png", 10, 262, 62, "wrist RGB")
thumb(f"{FR}/front_0.png", 78, 262, 62, "front RGB")
ax.text(10, 236, "proprio. state (8-d), depth*", fontsize=6.0, color=C["mut"], va="center")
ax.text(10, 214, "Instruction $\\ell$", fontsize=7.2, fontweight="bold", color=C["ink"], va="center")
ax.text(10, 199, "\u201cpick up the chocolate", fontsize=6.0, color=C["ink"], va="center", style="italic")
ax.text(10, 188, "  pudding\u201d", fontsize=6.0, color=C["ink"], va="center", style="italic")

# ---------------- (1) visibility check ----------------
box(160, 196, 150, 134, "plan", None, [], z=0.5)
ax.text(235, 318, "\u2460 Target visibility check", ha="center", fontsize=7.2, fontweight="bold", color=C["plan"])
ax.text(235, 305, "(once, first frame after settling)", ha="center", fontsize=5.8, color=C["mut"])
box(170, 258, 130, 36, "train", "Detector M", ["YOLOv8s-seg, front RGB"], tsize=6.6, lsize=5.9, r=4)
box(170, 222, 130, 28, "script", None, ["targets $\\mathcal{K}(\\ell)$ by rule"], lsize=5.9, r=4)
ax.text(235, 207, "$s=\\min_{k\\in\\mathcal{K}}\\;\\max_{d\\in D_k}\\;\\mathrm{conf}(d)$", ha="center", fontsize=6.2, color=C["ink"])
arrow((140, 300), (170, 280))
arrow((80, 205), (170, 236))

# branch point
arrow((310, 290), (348, 290))
ax.text(329, 312, "visible", fontsize=6.0, color="#2f855a", fontweight="bold", ha="center")
ax.text(329, 301, "$s\\geq0.25$", fontsize=6.0, color="#2f855a", ha="center")
poly([(310, 214), (330, 214), (330, 140)])
arrow((330, 140), (348, 140))
ax.text(333, 178, "not visible", fontsize=6.0, color=C["safe"], fontweight="bold", rotation=90, ha="left", va="center")

# ---------------- visible path ----------------
box(348, 268, 112, 44, "frozen", "$\\pi_{0.5}$ (frozen)", ["original instruction $\\ell$", "chunk $a_{t:t+9}\\in\\mathbb{R}^{10\\times7}$"], tsize=6.8, lsize=5.8)
arrow((460, 290), (478, 290))

# ---------------- (2) safety layer ----------------
box(478, 196, 160, 134, "safe", None, [], z=0.5)
ax.text(558, 318, "\u2461 Safety layer (UNI-S only)", ha="center", fontsize=7.2, fontweight="bold", color=C["safe"])
ax.text(558, 305, "no simulator state used at run time", ha="center", fontsize=5.8, color=C["mut"])
box(486, 268, 70, 30, "train", "Role det.", ["grasp / place"], tsize=6.0, lsize=5.6, r=3)
box(562, 268, 68, 30, "script", "Obstacles", ["from depth"], tsize=6.0, lsize=5.6, r=3)
box(486, 234, 144, 28, "script", "Harm lookahead", ["predicted 8-step path \u2229 obstacle"], tsize=6.0, lsize=5.6, r=3)
box(486, 202, 70, 28, "script", "Guided regen.", ["$v\\leftarrow v+\\lambda\\nabla J$"], tsize=5.8, lsize=5.6, r=3)
box(562, 202, 68, 28, "script", "Whole-body", ["CBF-QP"], tsize=5.8, lsize=5.6, r=3)
arrow((630, 290), (666, 290))
ax.text(648, 306, "$u_t$", fontsize=6.6, color=C["ink"], ha="center")

# robot / env
box(666, 196, 50, 134, "script", None, [], z=0.5)
ax.text(691, 274, "Robot", ha="center", fontsize=6.8, fontweight="bold", color=C["ink"])
ax.text(691, 260, "Franka", ha="center", fontsize=5.8, color=C["mut"])
ax.text(691, 249, "Panda", ha="center", fontsize=5.8, color=C["mut"])
ax.text(691, 230, "20 Hz", ha="center", fontsize=5.8, color=C["mut"])
# feedback to observation
poly([(691, 330), (691, 342), (150, 342)], ls=(0, (2, 2)))
arrow((150, 342), (142, 330), color=C["mut"], ls=(0, (2, 2)))
ax.text(420, 346.5, "next observation $o_{t+1}$ (replan every 5 steps)", fontsize=5.8, color=C["mut"], ha="center")
ax.text(480, 187, "UNI-N: \u2461 bypassed ($u_t=a_t$)", ha="left", fontsize=5.8, color=C["mut"], style="italic")

# ---------------- (3) search flow ----------------
box(348, 12, 368, 166, "plan", None, [], dashed=True, z=0.5)
ax.text(356, 167, "\u2462 Search: drawers $d$ = middle \u2192 top", fontsize=7.0, fontweight="bold",
        color=C["plan"], va="center")
box(358, 100, 96, 50, "frozen", "$\\pi_{0.5}$ (frozen)", ["\u201copen the $d$ drawer", "of the cabinet\u201d", "\u2264 400 steps"], tsize=6.4, lsize=5.6)
arrow((454, 125), (472, 125))
box(472, 100, 104, 50, "frozen", "Qwen2.5-VL-3B", ["(frozen) front + wrist:", "\u201cIs there a {target}", "visible in either image?\u201d"], tsize=6.0, lsize=5.5)
arrow((576, 125), (596, 125))
ax.text(586, 90, "$p(\\mathrm{yes})\\geq0.407$", fontsize=5.6, color="#2f855a", ha="center", fontweight="bold")
ax.text(586, 80, "or last $d$", fontsize=5.6, color="#2f855a", ha="center")
box(596, 100, 112, 50, "train", "Retrieval $\\pi_{0.5}$", ["fine-tuned on retrieval", "\u201cpick up the {target}\u201d", "\u2264 400 steps"], tsize=6.4, lsize=5.6)
arrow((600, 178), (600, 196), color=C["mut"])
ax.text(606, 187, "policy actions", fontsize=5.6, color=C["mut"], va="center")
# no -> scripted close -> next drawer
box(472, 24, 104, 34, "script", "Scripted close", ["release, retract, close $d$"], tsize=6.0, lsize=5.6, dashed=True)
arrow((524, 100), (524, 58))
ax.text(530, 79, "< 0.407", fontsize=5.6, color=C["safe"], fontweight="bold", va="center")
poly([(472, 41), (406, 41)], ls=(0, (2, 2)))
arrow((406, 41), (406, 100), ls=(0, (2, 2)))
ax.text(412, 66, "next $d$", fontsize=5.8, color=C["mut"], ha="left")
# thumbnails of the search
thumb(f"{FR}/front_355.png", 600, 30, 46, "middle: no")
thumb(f"{FR}/front_940.png", 654, 30, 46, "top: yes")

# ---------------- legend ----------------
lx, ly = 10, 150
ax.text(lx, ly, "Legend", fontsize=6.6, fontweight="bold", color=C["ink"])
for i, (k, s) in enumerate([("frozen", "frozen pretrained model"), ("train", "trained by us (own states)"),
                            ("script", "rule / script / geometry"), ("plan", "planning module")]):
    yy = ly - 16 - 15 * i
    ax.add_patch(FancyBboxPatch((lx, yy - 4.5), 16, 9, boxstyle="round,pad=0,rounding_size=2", lw=0.8, ec=C[k], fc=C[k + "_f"]))
    ax.text(lx + 22, yy, s, fontsize=5.9, color=C["ink"], va="center")
ax.text(lx, 64, "* depth only for UNI-S.", fontsize=5.6, color=C["mut"])
ax.text(lx, 52, "Modules exchange only images,", fontsize=5.6, color=C["mut"])
ax.text(lx, 41, "strings, scalars and actions.", fontsize=5.6, color=C["mut"])
ax.text(lx, 25, "Scripted steps bypass \u2461.", fontsize=5.6, color=C["mut"])

fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=300)
print("ok")
