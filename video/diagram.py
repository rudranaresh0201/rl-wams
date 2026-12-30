"""diagram.py   How the RL part plugs into the frozen world-action model. The pictures, the video noise and the 32 numbers are from the exam (table 900, third decision); the small action noise square is only a symbol."""
import io, os, sys, zipfile, numpy as np; from PIL import Image, ImageDraw, ImageFont, ImageOps
V = os.path.dirname(os.path.abspath(__file__)) + "/"; K = 2; BG, INK, DIM, LINE, BOX, GO = (14, 14, 14), (240, 240, 236), (158, 158, 154), (120, 120, 118), (27, 27, 27), (72, 199, 116)
im = Image.new("RGB", (1920 * K, 1080 * K), BG); d = ImageDraw.Draw(im)
def font(z, w="Medium"): f = ImageFont.truetype("/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf", z * K); f.set_variation_by_name(w); return f
def text(x, y, t, z=26, c=INK, w="Medium", a="mm"): d.multiline_text((x * K, y * K), t, c, font(z, w), anchor=a, align={"l": "left", "m": "center", "r": "right"}[a[0]], spacing=7 * K)
def box(x, y, w, h, c=LINE, fill=BOX, t=2): d.rounded_rectangle((x * K, y * K, (x + w) * K, (y + h) * K), 12 * K, fill, c, t * K)
def arrow(*P, c=INK, t=3, dash=False):
    P = [np.array(p, float) * K for p in P]; u = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]); n = np.array([-u[1], u[0]]); Q = P[:-1] + [P[-1] - u * 12 * K]
    for a, b in zip(Q, Q[1:]):
        m = max(1, int(np.linalg.norm(b - a) / (9 * K))) if dash else 1
        for i in range(0, m, 2): d.line([*(a + (b - a) * i / m), *(a + (b - a) * min(i + 1, m) / m)], c, t * K)
        if not dash: d.ellipse([*(b - t * K / 2), *(b + t * K / 2)], c)
    d.polygon([tuple(P[-1]), tuple(P[-1] - u * 16 * K + n * 8 * K), tuple(P[-1] - u * 16 * K - n * 8 * K)], c)
def put(p, x, y, w, h, c=LINE, how=Image.LANCZOS): im.paste(p.convert("RGB").resize((w * K, h * K), how), (x * K, y * K)); d.rectangle((x * K, y * K, (x + w) * K, (y + h) * K), None, c, 2 * K)
z = np.load(V + "film/film_900_trained.npz"); pic = lambda k, i, wrist=False: ImageOps.mirror(Image.open(io.BytesIO(z[f"{k}_8_{i}"].tobytes())).crop((160, 0, 320, 160) if wrist else (0, 0, 160, 160)))
M = 2; x = zipfile.ZipFile(sys.argv[1]); a = np.load(io.BytesIO(x.read("run/steps_900_trained.npy")))[M, 0].astype(np.float32)[:, 1:]; assert a.size == 38400          # the third decision; all 38,400 numbers, one pixel each
t = np.stack([a[..., :10], a[..., 10:]]).reshape(16, 24, 10, 10).transpose(0, 2, 1, 3).reshape(160, 240); static = Image.fromarray(((t + 2.5) / 5 * 255).clip(0, 255).astype(np.uint8))
n = next(n for n in x.namelist() if "buf_test/" in n and "900" in n and "trained" in n); e = np.load(io.BytesIO(x.read(n))); u = e["u"][M]; assert u.shape == (32,); print(n, "32 numbers from", round(float(u.min()), 2), "to", round(float(u.max()), 2))

text(960, 52, "Where RL plugs into a world-action model", 46, w="SemiBold")
box(440, 118, 980, 420); text(470, 152, "Cosmos3-Edge world-action model, 4.6B", 28, w="SemiBold", a="lm"); text(1390, 152, "frozen", 28, DIM, "SemiBold", "rm")
box(478, 205, 190, 82, fill=BG); text(573, 246, "text tokens", 24); box(478, 360, 190, 82, fill=BG); text(573, 401, "video encoder\n(VAE)", 24)
box(740, 190, 440, 312, fill=BG); text(960, 224, "transformer, 28 layers", 26, w="SemiBold"); box(765, 258, 390, 58); text(960, 287, "reads the instruction", 24); box(765, 362, 390, 116); text(960, 402, "makes video + actions", 24); text(960, 442, "8 flow-matching steps", 22, DIM); arrow((960, 316), (960, 362), c=DIM)
box(1216, 205, 172, 82, fill=BG); text(1302, 246, "video decoder\n(VAE)", 24)
text(215, 150, "instruction", 24, DIM); box(60, 172, 310, 84); text(215, 214, "put the black bowl at the\nfront on the plate", 23)
text(215, 306, "two cameras, now", 24, DIM); put(pic(M, 0), 60, 326, 150, 150); put(pic(M, 0, True), 220, 326, 150, 150)
arrow((370, 214), (424, 214), (424, 246), (478, 246)); arrow((370, 401), (478, 401)); arrow((668, 246), (765, 287)); arrow((668, 401), (765, 401))
arrow((1155, 385), (1190, 385), (1190, 246), (1216, 246)); text(1690, 150, "imagined video, next 16 frames", 24, DIM)
for i, f in enumerate((4, 10, 16)): put(pic(M, f), 1500 + i * 128, 176, 122, 122)
arrow((1388, 246), (1500, 246)); arrow((1155, 446), (1500, 446)); box(1500, 404, 378, 84); text(1689, 446, "next 16 robot moves", 26); arrow((1689, 488), (1689, 574)); box(1500, 574, 378, 84); text(1689, 616, "robot moves, looks again", 26)

put(static, 948, 596, 225, 150, GO, Image.NEAREST); text(930, 652, "video noise", 28, w="SemiBold", a="rm"); text(930, 690, "38,400 numbers, normally random", 23, DIM, a="rm"); arrow((1060, 596), (1060, 478), c=GO, t=4)
g = np.random.default_rng(0).normal(size=(10, 16)); put(Image.fromarray(((g + 2.5) / 5 * 255).clip(0, 255).astype(np.uint8)), 1235, 626, 96, 60, how=Image.NEAREST); text(1283, 712, "action noise\nstays random", 22, DIM); arrow((1283, 626), (1283, 566), (1120, 566), (1120, 478), c=DIM)

put(pic(M, 0), 60, 806, 120, 120, GO); put(pic(M, 0, True), 188, 806, 120, 120, GO); text(184, 950, "cameras + 8 joint numbers", 23, DIM)
box(375, 806, 290, 120, GO); text(520, 846, "RL network (SAC)", 28, GO, "SemiBold"); text(520, 886, "1M, the only part that learns", 19)
for i, v in enumerate(u): X0 = 722 + i * 5.6; h = float(v) * 52; d.rectangle((X0 * K, (866 - max(h, 0)) * K, (X0 + 4) * K, (866 - min(h, 0)) * K), GO)
text(811, 950, "32 numbers", 23, DIM); box(945, 806, 230, 120, GO); text(1060, 866, "fixed random map\n32 to 38,400", 23)
arrow((308, 866), (375, 866), c=GO, t=4); arrow((665, 866), (714, 866), c=GO, t=4); arrow((904, 866), (945, 866), c=GO, t=4); arrow((1060, 806), (1060, 746), c=GO, t=4)
arrow((1689, 658), (1689, 1012), (520, 1012), (520, 926), c=GO, dash=True); text(1100, 1040, "reward, only while training: 1 if the right bowl is on the plate, else 0", 23, GO)
im.save(V + "diagram.png"); im.resize((1920, 1080), Image.LANCZOS).save(sys.argv[2]); print("saved", im.size, os.path.getsize(V + "diagram.png") // 1000, "KB")
