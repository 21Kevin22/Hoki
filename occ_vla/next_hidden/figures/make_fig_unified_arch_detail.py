"""Detailed architecture figure of the unified system: layers and tensor shapes of every module.
python figures/make_fig_unified_arch_detail.py <frames dir> <out stem> -> <out>.pdf, <out>.png (300 dpi)
Numbers checked against code (2026-12-22):
  pi0.5: openpi pi05_libero (action_horizon 10, max_token_len 200, discrete_state_input False -> state not used),
    SigLIP So400m/14 (27 layers, width 1152), gemma_2b (18, 2048, 8 heads, MLP 16384), gemma_300m (18, 1024, MLP 4096),
    10 flow steps (pi0.py num_steps=10), action_dim 32 padded, LIBERO uses the first 7, replan every 5.
  Retrieval pi0.5: train78.py / train35_ft57.build, gemma_2b_lora (rank 16) + gemma_300m_lora (rank 32).
  Qwen2.5-VL-3B: HF config (vision depth 32, width 1280, patch 14, merge 2, window 112, full attn at 7/15/23/31;
    LLM 36 layers, width 2048, 16 heads), images resized to 448 (k42_vlm SIDE, qwen77_server), p(yes) from the first
    generated token's raw logits (k42_vlm.ask). Threshold 0.407 (78).
  Detector M / role detector: YOLOv8s-seg, imgsz 256 (train85.sh), 32 classes (data_Mp), threshold 0.25.
  Safety layer: (73)/(85) R73 unprivileged CQBG (lam 0.1, margin 6 cm, gamma 0.5, delta 0.5 cm, 34 spheres, H = 8)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

FR, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6, "mathtext.fontset": "dejavusans"})
C = dict(frozen="#2b6cb0", frozen_f="#e6f0fb", train="#c05621", train_f="#fdeee2", plan="#6b46c1", plan_f="#f3effc",
         safe="#c53030", safe_f="#fdf0f0", script="#718096", script_f="#f4f5f7", ink="#1a202c", mut="#4a5568", ok="#2f855a")
W, H = 7.2, 5.9
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 720); ax.set_ylim(0, 590); ax.axis("off")


def rect(x, y, w, h, kind, dashed=False, z=1, r=5, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", lw=lw, ec=C[kind],
                                fc=C[kind + "_f"], ls=(0, (3, 2)) if dashed else "-", zorder=z))


def txt(x, y, s, size=5.6, color=None, bold=False, ha="left", va="center", italic=False, z=4):
    ax.text(x, y, s, fontsize=size, color=color or C["ink"], fontweight="bold" if bold else "normal", ha=ha, va=va,
            style="italic" if italic else "normal", zorder=z)


def block(x, y, w, h, kind, title, lines, tsize=6.2, lsize=5.3, step=9.2, z=2, dashed=False, tcolor=None):
    """box with a bold title on top and left-aligned lines below"""
    rect(x, y, w, h, kind, dashed=dashed, z=z, r=4)
    txt(x + 5, y + h - 8, title, tsize, tcolor or (C[kind] if kind != "script" else C["ink"]), bold=True, z=z + 1)
    for i, s in enumerate(lines):
        txt(x + 5, y + h - 8 - step * (i + 1) - 1, s, lsize, z=z + 1)


def arrow(p, q, color=None, ls="-", lw=0.9, z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, lw=lw, color=color or C["mut"], ls=ls,
                                 zorder=z, shrinkA=0, shrinkB=0))


def line(pts, color=None, ls="-", lw=0.9, z=3):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=color or C["mut"], lw=lw, ls=ls, zorder=z)


def thumb(path, x, y, s, label=None):
    ax.imshow(Image.open(path).convert("RGB"), extent=(x, x + s, y, y + s), zorder=2)
    ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="square,pad=0", lw=0.5, ec="#a0aec0", fc="none", zorder=3))
    if label:
        txt(x + s / 2, y - 5, label, 5.2, C["mut"], ha="center", va="top")


# ================= inputs =================
txt(10, 578, "Input (per control step $t$)", 6.6, bold=True)
thumb(f"{FR}/wrist_0.png", 10, 508, 56, "wrist RGB")
thumb(f"{FR}/front_0.png", 72, 508, 56, "front RGB")
txt(10, 491, "$I^{f}_t, I^{w}_t$: 256\u00d7256\u00d73", 5.4)
txt(10, 481, "depth $D_t$: 256\u00d7256 (UNI-S)", 5.2, C["mut"])
txt(10, 470, "instruction $\\ell$: \u201cpick up", 5.2)
txt(10, 460, "the chocolate pudding\u201d", 5.2)

# ================= (1) visibility check =================
rect(8, 268, 146, 178, "plan", z=0.5)
txt(14, 437, "\u2460 Visibility check", 6.4, C["plan"], bold=True)
txt(14, 428, "once, first frame only", 5.0, C["mut"])
block(14, 386, 134, 34, "script", "Target rule",
      ["$\\ell\\to$ target classes $\\mathcal{K}(\\ell)$", "(table of the 40 LIBERO instructions)"], lsize=5.0)
block(14, 318, 134, 62, "train", "Detector M: YOLOv8s-seg",
      ["11.8M; in: $I^{f}$ 3\u00d7256\u00d7256", "CSPDarknet-C2f \u2192 PAN-FPN \u2192", "heads at 32\u00b2, 16\u00b2, 8\u00b2",
       "out: boxes, conf (32 cls), masks"], lsize=5.0, step=8.6)
block(14, 272, 134, 40, "script", "Score",
      ["$s=\\min_{k\\in\\mathcal{K}}\\,\\max_{d\\in D_k}\\mathrm{conf}(d)$", "visible iff $s\\geq0.25$"], lsize=5.2, step=12)
line([(128, 516), (150, 516), (150, 350)]); arrow((150, 350), (148, 350))
arrow((104, 455), (104, 420))
arrow((81, 386), (81, 380)); arrow((81, 318), (81, 312))

# ================= pi0.5 =================
rect(166, 368, 312, 212, "frozen", z=0.5)
txt(172, 571, "$\\pi_{0.5}$ (frozen, pi05_libero, ~3.3B)", 6.6, C["frozen"], bold=True)
txt(172, 561, "image slots: front, wrist, (3rd empty, masked). Proprio. state is not an input.", 5.1, C["mut"])
for x, ttl, ls in [(172, "SigLIP So400m/14", ["~400M, 27 layers", "width 1152", "in: 3\u00d7224\u00d7224 / slot", "patch 14 \u2192 16\u00d716", "= 256 tokens / image", "linear proj. \u2192 2048", "out: 2\u00d7256 image tok."]),
                   (274, "Gemma 2B (VLM)", ["~2.6B, 18 layers", "width 2048, 8 heads", "MLP 16384", "prefix: 512 image tok.", "  + \u2264200 text tok. ($\\ell$)", "bidirectional attention", "out: KV cache"]),
                   (376, "Action expert", ["Gemma 300M, 18 layers", "width 1024, MLP 4096", "in: $x_\\tau\\in\\mathbb{R}^{10\\times32}$, $\\tau$", "($\\tau$ via adaRMSNorm)", "attends to prefix KV", "out: $v_\\tau\\in\\mathbb{R}^{10\\times32}$"])]:
    block(x, 446, 96, 106, "frozen", ttl, ls, lsize=5.1, step=9.6)
arrow((268, 500), (274, 500)); arrow((370, 500), (376, 500))
rect(172, 376, 300, 58, "script", z=2, r=4)
txt(178, 425, "Flow matching, 10 Euler steps ($\\tau$: 1 \u2192 0)", 5.8, bold=True)
txt(178, 414, "$x_1\\sim\\mathcal{N}(0,I)$,  $x_{\\tau-0.1}=x_\\tau-0.1\\,v_\\tau$", 5.3)
txt(178, 403, "chunk $a_{t:t+9}=x_0[:,\\,:7]$ (un-normalized) $\\in\\mathbb{R}^{10\\times7}$", 5.3)
txt(178, 391, "execute the first 5 actions, then re-plan", 5.2, C["mut"])
line([(418, 446), (418, 434)]); arrow((440, 434), (440, 446))
txt(446, 440, "\u00d710", 5.4, C["mut"])
arrow((128, 536), (166, 536)); txt(147, 541, "$I^{f}, I^{w}, \\ell$", 5.0, ha="center", va="bottom")
# branch from (1)
line([(148, 292), (160, 292)])
line([(160, 200), (160, 500)]); arrow((160, 500), (172, 500))
txt(163, 420, "visible", 5.6, C["ok"], bold=True, va="center"); ax.texts[-1].set_rotation(90)
txt(163, 285, "not visible", 5.6, C["safe"], bold=True); ax.texts[-1].set_rotation(90)

# ================= safety layer =================
rect(488, 300, 224, 280, "safe", z=0.5)
txt(494, 571, "\u2461 Safety layer (UNI-S only)", 6.4, C["safe"], bold=True)
txt(494, 561, "no simulator state is read at run time", 5.1, C["mut"])
block(494, 512, 212, 42, "train", "Role detector: YOLOv8s-seg (once, $t$ = 20)",
      ["in: $I^{f}$ 3\u00d7256\u00d7256; out: grasped object and", "place target (never constrained)"], tsize=5.9, lsize=5.1, step=9)
block(494, 466, 212, 40, "script", "Obstacle boxes from depth",
      ["$D$ \u2192 3D points, minus robot and roles \u2192", "axis-aligned boxes; re-fit every 5 steps"], tsize=5.9, lsize=5.1, step=9)
block(494, 420, 212, 40, "script", "Harm lookahead ($H$ = 8 steps)",
      ["predicted path of hand, held object and 34", "arm spheres \u2229 boxes \u2192 protected set $\\mathcal{O}$"], tsize=5.9, lsize=5.1, step=9)
block(494, 362, 212, 52, "script", "Guided regeneration (if $\\mathcal{O}\\neq\\emptyset$)",
      ["re-sample $\\pi_{0.5}$; at each Euler step $\\hat{x}_0=x_\\tau-\\tau v_\\tau$,",
       "$J=\\Sigma_k\\max(0,\\,6\\,\\mathrm{cm}-d(p_k,\\mathcal{O}))^2$ on hand path $p_{1..10}$",
       "$v_\\tau\\leftarrow v_\\tau+\\lambda\\nabla J$, $\\lambda=0.1$"], tsize=5.9, lsize=5.1, step=10)
block(494, 306, 212, 50, "script", "Whole-body CBF-QP (every step)",
      ["$\\min_u\\|u-a_t\\|^2$ s.t. $h_i(t{+}1)\\geq(1-\\gamma)\\,h_i(t)$, $\\gamma$ = 0.5",
       "$h_i$ = dist(sphere $i$, $\\mathcal{O}$) $-$ 0.5 cm; 34 spheres (links",
       "3\u20137, hand) + held object; gripper unchanged"], tsize=5.9, lsize=5.1, step=9)
for y0, y1 in [(512, 506), (466, 460), (420, 414), (362, 356)]:
    arrow((600, y0), (600, y1))
arrow((478, 500), (494, 500))
txt(486, 507, "$a_{t:t+9}$", 5.2, ha="center", va="bottom")
# robot
block(488, 262, 224, 30, "script", "Robot: Franka Panda, OSC_POSE, 20 Hz",
      ["$u_t\\in\\mathbb{R}^7$ = ($\\Delta$pos 3, $\\Delta$rot 3, gripper 1);  UNI-N: $u_t=a_t$"], tsize=5.9, lsize=5.1, step=9)
arrow((600, 306), (600, 292))
line([(712, 277), (716, 277), (716, 586), (60, 586), (60, 578)], ls=(0, (2, 2)))
txt(400, 589, "next observation", 5.2, C["mut"], ha="center", va="bottom")

# ================= (3) search flow =================
rect(166, 8, 546, 244, "plan", dashed=True, z=0.5)
txt(172, 243, "\u2462 Search flow (only if not visible): drawers $d$ = middle \u2192 top", 6.4, C["plan"], bold=True)
arrow((160, 200), (172, 200))
block(172, 150, 112, 82, "frozen", "Open: $\\pi_{0.5}$ (frozen)",
      ["same model as above", "$\\ell_d$ = \u201copen the $d$ drawer", "of the cabinet\u201d", "until open, \u2264 400 steps",
       "out: $a\\in\\mathbb{R}^{10\\times7}$ \u2192 \u2461 \u2192 robot"], step=9.4)
rect(296, 92, 214, 140, "frozen", z=1.5, r=4)
txt(302, 224, "Query: Qwen2.5-VL-3B (frozen)", 6.2, C["frozen"], bold=True)
block(302, 160, 94, 56, "frozen", "Vision encoder",
      ["ViT, 32 layers, w 1280", "patch 14, window attn.", "(full attn. 4 layers)", "2\u00d72 merge \u2192 2048"], tsize=5.6, lsize=5.0, step=8.6, z=2)
block(404, 160, 100, 56, "frozen", "LLM Qwen2.5-3B",
      ["36 layers, width 2048", "16 heads, MLP 11008", "in: 2\u00d7256 image tok.", "+ question text"], tsize=5.6, lsize=5.0, step=8.6, z=2)
arrow((396, 188), (404, 188))
for i, (t_, sz, kw) in enumerate([("in: $I^{f}, I^{w}$ resized to 448\u00b2 \u2192 32\u00d732 patches \u2192 256 tok. each", 4.9, {}),
        ("\u201cIs there a {target} visible in either image?", 4.9, dict(italic=True)),
        ("Answer yes or no.\u201d", 4.9, dict(italic=True)),
        ("out: first-token logits \u2192 $p(\\mathrm{yes})=\\sigma(z_{\\mathrm{yes}}-z_{\\mathrm{no}})$", 4.9, {}),
        ("$p\\geq0.407$ \u2192 retrieve;  $p<0.407$ \u2192 close", 5.1, dict(bold=True)),
        ("last drawer: retrieve without asking", 4.9, dict(color=C["mut"]))]):
    txt(302, 149 - 9.6 * i, t_, sz, **kw)
block(518, 150, 188, 82, "train", "Retrieve: $\\pi_{0.5}$ + LoRA (fine-tuned)",
      ["same architecture as above", "LoRA: Gemma 2B rank 16, expert rank 32", "trained on our retrieval demos (own states)", "\u201cpick up the {target}\u201d, \u2264 400 steps",
       "out: $a\\in\\mathbb{R}^{10\\times7}$ \u2192 \u2461 \u2192 robot"], step=9.4)
arrow((284, 190), (296, 190)); arrow((510, 190), (518, 190))
block(296, 22, 140, 50, "script", "Scripted close",
      ["release, retract, push drawer $d$ shut", "(no policy; \u2461 not applied)", "\u2192 next drawer"], step=9, dashed=True)
arrow((380, 96), (380, 72))
line([(296, 47), (228, 47)], ls=(0, (2, 2))); arrow((228, 47), (228, 150), ls=(0, (2, 2)))
thumb(f"{FR}/front_355.png", 530, 40, 70, "middle open: $p$ low")
thumb(f"{FR}/front_940.png", 616, 40, 70, "top open: target")
arrow((700, 232), (700, 262))

# ================= legend =================
lx, ly = 12, 210
txt(lx, ly, "Legend", 6.2, bold=True)
for i, (k, s) in enumerate([("frozen", "frozen pretrained"), ("train", "trained by us"), ("script", "rule / geometry / script"),
                            ("plan", "planning stage"), ("safe", "safety layer")]):
    yy = ly - 14 - 12.5 * i
    ax.add_patch(FancyBboxPatch((lx, yy - 4), 14, 8, boxstyle="round,pad=0,rounding_size=2", lw=0.8, ec=C[k], fc=C[k + "_f"]))
    txt(lx + 19, yy, s, 5.4)
txt(lx, 128, "Modules pass only images, strings,", 5.0, C["mut"])
txt(lx, 119, "one scalar ($s$, $p$) and actions;", 5.0, C["mut"])
txt(lx, 110, "no internal features are shared.", 5.0, C["mut"])
txt(lx, 96, "Detector training labels come from", 5.0, C["mut"])
txt(lx, 87, "simulator segmentation of our own", 5.0, C["mut"])
txt(lx, 78, "states; never read at run time.", 5.0, C["mut"])

fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
print("ok")
