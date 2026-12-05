# slide 8 v2 (2026-12-05): panels (a)+(b) only; the command bar chart (c) moved to the speaker notes
exec(open("fig_mech.py").read())
BLUE = (38, 92, 160)
def bd(p):
    q = Mm.T@(np.asarray(p)-cm); cl = np.clip(q, -sm, sm); return np.linalg.norm(q-cl), cm+Mm@cl
def hlist(st): return [bd(c)[0]-r-0.005 for c, r in zip(st["centres"], st["radii"])]
T0 = 57
W, H = 1420, 640; C = Image.new("RGBA", (W, H), (255, 255, 255, 255)); D = ImageDraw.Draw(C)
# ---- (a) spheres on the real frame ----
x0, y0, sz, s = 180, 0, 500, 1.18
img = frame("cqbg46", T0).crop((x0, y0, x0+sz, y0+sz)).resize((int(sz*s), int(sz*s)), Image.LANCZOS)
def T(p): return ((p[0]-x0)*s, (p[1]-y0)*s)
st = rq["steps"][T0]; hs = hlist(st); k = int(np.argmin(hs))
lay = Image.new("RGBA", img.size, (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
cuv, _ = project(P, box_corners(MILK), flip=False); hb = [T(p) for p in hull(cuv)]
ld.polygon(hb, fill=(192, 57, 43, 45))
order = np.argsort([-np.linalg.norm(np.asarray(c)-CP) for c in st["centres"]])
for i in order:
    (u, v), rp = sph_px(st["centres"][i], st["radii"][i]); X, Y = T((u, v)); R_ = rp*s
    g = st["groups"][i]; col = TEAL if g == "arm" else BLUE
    if i == k: ld.ellipse([X-R_, Y-R_, X+R_, Y+R_], fill=(192, 57, 43, 120), outline=RED+(255,), width=4)
    else: ld.ellipse([X-R_, Y-R_, X+R_, Y+R_], fill=col+(40,), outline=col+(230,), width=3)
img.alpha_composite(lay); d = ImageDraw.Draw(img)
dashed(d, hb+hb[:1], RED, 4, 12, 7)
c_k = np.asarray(st["centres"][k]); _, pn = bd(c_k)
(u, v), _ = project(P, [c_k, pn], flip=False)[0], None
a_, b_ = T(u), T(v); d.line([a_, b_], fill=INK, width=4); d.ellipse([a_[0]-6, a_[1]-6, a_[0]+6, a_[1]+6], fill=INK); d.ellipse([b_[0]-6, b_[1]-6, b_[0]+6, b_[1]+6], fill=RED)
label(d, (300, 62), f"closest: wrist (link 6)\nhᵢ = {hs[k]*100:.1f} cm", 20, RED, True)
d.line([(330,118),(a_[0]+30,a_[1]-30)],fill=RED,width=3)
label(d, (hb[0][0]+60, 470), "O: carton predicted to move", 20, RED)
label(d, (10, 10), "robot as spheres:      arm      hand / fingers", 19, INK)
d.ellipse([180, 14, 198, 32], outline=TEAL, width=4); d.ellipse([255, 14, 273, 32], outline=BLUE, width=4)
C.alpha_composite(img, (0, 40)); D.rectangle([0, 40, img.size[0]-1, 40+img.size[1]-1], outline=(200, 205, 212), width=2)
D.text((0, 4), f"Camera view at step {T0}: the robot as spheres", font=font(23, True), fill=INK)
# ---- (b) clearance over time ----
bx, by, bw, bh = 640, 62, 770, 572
D.text((bx, 4), "Gap h between the robot and the carton, over time", font=font(23, True), fill=INK)
t0, t1, hlo, hhi = 40, 90, -0.08, 0.08
def P2(t, h): return (bx+70+(t-t0)/(t1-t0)*(bw-90), by+10+(hhi-h)/(hhi-hlo)*(bh-60))
z = np.load("cqbg46.npz"); corr = np.abs(z["a"]-z["u"]).max(1) > 1e-6
for t in range(t0, t1):
    if t < len(corr) and corr[t]: D.rectangle([P2(t-0.5, hhi)[0], P2(t, hhi)[1], P2(t+0.5, hlo)[0], P2(t, hlo)[1]], fill=(250, 226, 222))
for h in np.arange(-0.08, 0.081, 0.02):
    D.line([P2(t0, h), P2(t1, h)], fill=(232, 235, 239), width=1); D.text((P2(t0, h)[0]-10, P2(t0, h)[1]), f"{h*100:.0f}", font=font(17), fill=GRAY, anchor="rm")
D.line([P2(t0, 0), P2(t1, 0)], fill=INK, width=2); D.line([P2(t0, -0.005), P2(t1, -0.005)], fill=(150, 150, 150), width=1)
for t in range(t0, t1+1, 10): D.text((P2(t, hlo)[0], P2(t, hlo)[1]+8), str(t), font=font(17), fill=GRAY, anchor="mt")
D.text((bx+70+(bw-90)/2, by+bh-18), "step", font=font(18), fill=GRAY, anchor="mm")
D.text((bx+36, by+4), "h [cm]", font=font(17), fill=GRAY, anchor="lb")
c0h = [P2(t, min(hlist(r0["steps"][t]))) for t in range(t0, 64)]
qh = [P2(t, min(hlist(rq["steps"][t]))) for t in range(t0, t1)]
dashed(D, c0h, GRAY, 4, 12, 7); D.line(qh, fill=RED, width=5, joint="curve")
x_, y_ = c0h[-1]; D.text((x_+8, y_), "π0.5 only: carton moves (step 63)", font=font(18), fill=GRAY, anchor="lm")
D.text(P2(65, -0.058), "ours: the QP corrects in the\nshaded steps, h stays ≈ 0", font=font(18, True), fill=RED, anchor="lm")
D.text(P2(41, 0.006), "h = 0 (the fence)", font=font(16), fill=INK, anchor="lb"); D.text(P2(41, -0.007), "touching the carton", font=font(16), fill=GRAY, anchor="lt")
C.convert("RGB").save(sys.argv[1] if len(sys.argv) > 1 else "cbf_fig2.png")
