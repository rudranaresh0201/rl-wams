"""compose.py SHOT OUT.mp4 ...   Builds the launch video from recorded tries. Text on screen: title, scores, tiny tags."""
import os, sys, io, subprocess, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import redraw; from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H, FPS = 1920, 1080, 30; BG, INK, DIM, GOOD, BAD = (14, 14, 14), (240, 240, 236), (150, 150, 146), (72, 199, 116), (226, 84, 74); HERE = os.path.dirname(os.path.abspath(__file__)); CAM = lambda: redraw.free([-.09, .03, .97], 180, -30, .80)
def font(size, weight="Regular"): f = ImageFont.truetype("/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf", size); f.set_variation_by_name(weight); return f
class Film:
    def __init__(s, path): s.q = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-threads", "4", "-crf", "16", "-preset", "veryfast", "-movflags", "+faststart", path], stdin=subprocess.PIPE); s.n = 0
    def add(s, im, k=1): b = np.asarray(im.convert("RGB")).tobytes(); [s.q.stdin.write(b) for _ in range(k)]; s.n += k
    def close(s): s.q.stdin.close(); assert s.q.wait() == 0; print(f"{s.n / FPS:.1f} s", flush=True)
PW, PH, TOP = 945, 850, 120; X = (10, 965)
def base(title):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); d.text((W // 2, 60), title, INK, font(50, "SemiBold"), anchor="mm"); return im
def names(d, right=None):
    for x, t in zip(X, ("random noise", "noise picked by RL")): d.text((x + 6, TOP + PH + 48), t, INK, font(40, "Medium"), anchor="lm")
def opening(out, bad, good, title, a=40, b=125, speed=2, hold=.9, note="", bad_at=None):
    m, s = redraw.load(f"{HERE}/look_scene/scene.mjb"); n = int((b - a) / (20 * speed) * FPS); T = [a + i * 20 * speed / FPS for i in range(n + 1)]; L, R = (dict(np.load(p)) for p in (bad, good)); assert not L["ok"] and R["ok"]
    def pack(x): b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=97, subsampling=0); return b
    P = [[pack(x) for x in redraw.frames(m, s, d, CAM(), PW, PH, T)] for d in (L, R)]; del m, s; end = [len(L["states"]) - 1, len(R["states"]) - 1]; f = Film(out)
    for i, t in enumerate(T):
        im = base(title); d = ImageDraw.Draw(im); [im.paste(Image.open(P[k][i]), (X[k], TOP)) for k in (0, 1)]; names(d); d.text((W - 16, H - 14), note, DIM, font(22), anchor="rs")
        if t >= end[1] or i == n: d.text((X[1] + PW - 8, TOP + PH + 48), "correct bowl", GOOD, font(40, "SemiBold"), anchor="rm"); d.rectangle((X[1], TOP, X[1] + PW - 1, TOP + PH - 1), outline=GOOD, width=8)
        if i == n or (bad_at and t >= bad_at): d.text((X[0] + PW - 8, TOP + PH + 48), "wrong bowl", BAD, font(40, "SemiBold"), anchor="rm"); d.rectangle((X[0], TOP, X[0] + PW - 1, TOP + PH - 1), outline=BAD, width=8)
        f.add(im, 1 if i < n else int(hold * FPS) + 1)
    f.close()
def tiles(files, folder, step=4, tw=92, th=85):          # every try as a strip of small pictures, drawn at double size and shrunk
    os.makedirs(folder, exist_ok=True); m, s = redraw.load(f"{HERE}/look_scene/scene.mjb"); u = time.time(); k = 0
    for p in files:
        o = f"{folder}/{os.path.basename(p)}"
        if os.path.exists(o): continue
        d = dict(np.load(p)); n = len(d["states"]); J = []
        for x in redraw.frames(m, s, d, CAM(), 2 * tw, 2 * th, [*range(0, n - 1, step), n - 1], aa=2): b = io.BytesIO(); Image.fromarray(x).resize((tw, th), Image.LANCZOS).save(b, "JPEG", quality=90); J.append(np.frombuffer(b.getvalue(), np.uint8))
        np.savez(o, *J, ok=d["ok"], steps=n - 1); k += 1
    print(f"{k} tries drawn in {time.time() - u:.0f}s", flush=True)
def wall(out, folder, tables, title, secs=7, hold=1, step=4, note="", left="original", right="trained", tw=92, th=85):
    side = []; G = int(np.ceil(len(tables)**.5)); dx, dy = (PW - G * tw) // 2, (PH - G * th) // 2
    for kind in (left, right):
        side.append([]); 
        for q in tables: z = np.load(f"{folder}/{q}_{kind}.npz"); side[-1].append(([z[f"arr_{i}"].tobytes() for i in range(len(z.files) - 2)], bool(z["ok"]), int(z["steps"])))
    f = Film(out); N = int(secs * 15); big = font(76, "Bold"); now = [Image.new("RGB", (PW, PH), BG) for _ in side]; ready = set()
    for i in range(N + 1):
        t = 400 * i / N; im = base(title); d = ImageDraw.Draw(im); names(d); d.text((W - 16, 24), note, DIM, font(22), anchor="rt")
        for k, (x0, S) in enumerate(zip(X, side)):
            for c, (J, ok, n) in enumerate(S):          # a finished table never changes again, so it is drawn once
                if (k, c) in ready: continue
                done = t >= n; p = Image.open(io.BytesIO(J[min(int(t // step), len(J) - 1) if not done else -1])).convert("RGB")
                if done: p = Image.blend(p, Image.new("RGB", p.size, GOOD if ok else BAD), .45); ready.add((k, c))
                now[k].paste(p.crop((2, 2, tw - 2, th - 2)), (dx + c % G * tw + 2, dy + c // G * th + 2))
            im.paste(now[k], (x0, TOP)); d.text((x0 + PW - 8, TOP + PH + 50), f"{sum(S[c][1] for c in range(len(S)) if (k, c) in ready)}/{len(S)}", INK if k == 0 else GOOD, big, anchor="rm")
        f.add(im, 2 if i < N else int(hold * FPS))
    f.close()
def ease(x): x = min(max(x, 0), 1); return x * x * (3 - 2 * x)
def main_video(out, q, states, films, tiles_at, scores, title, a, b, speed, bad_at, decisions=(0, 1, 2, 3), hold=.7, film=2.6, end=2.3, tag="", part=0):
    """One table: both tries side by side -> rewind -> the starting noise of both, turned in 8 steps into the imagined film -> score on all tables. scores: (random, RL, tables), read from the exam files."""
    n = int((b - a) / (20 * speed) * FPS); T = [a + i * 20 * speed / FPS for i in range(n + 1)]; D = [dict(np.load(f"{states}/{q}_{k}.npz")) for k in ("original", "trained")]; assert not D[0]["ok"] and D[1]["ok"]
    def pack(x): c = io.BytesIO(); Image.fromarray(x).save(c, "JPEG", quality=97, subsampling=0); return c
    if part in (0, 1): m, s = redraw.load(f"{HERE}/look_scene/scene.mjb"); P = [[pack(x) for x in redraw.frames(m, s, d, CAM(), PW, PH, T)] for d in D]; del m, s
    last = len(D[1]["states"]) - 1; f = Film(out); Z = [np.load(f"{films}/film_{q}_{k}.npz") for k in ("original", "trained")]; got = {}
    def dream(k, d, st, i):          # main camera only (left half), turned back from the mirrored view the model sees. The model imagines at 160x160, so it is shown smaller and lightly sharpened, no detail is invented
        while len(got) > 24: got.pop(next(iter(got)))          # keep only the newest few, the laptop is small
        if (k, d, st, i) not in got: x = Image.open(io.BytesIO(Z[k][f"{d}_{st}_{i}"].tobytes())).convert("RGB").crop((0, 8, 160, 152)).transpose(Image.FLIP_LEFT_RIGHT).resize((760, 684), Image.LANCZOS).filter(ImageFilter.UnsharpMask(3, 130, 2)); got[k, d, st, i] = Image.new("RGB", (PW, PH), BG); got[k, d, st, i].paste(x, ((PW - 760) // 2, 116))
        return got[k, d, st, i]
    def page(L, note, bad=False, good=False, k=1, chip=""):
        im = base(title); d = ImageDraw.Draw(im); [im.paste(L[j], (X[j], TOP)) for j in (0, 1)]; names(d); d.text((W - 16, H - 14), note, DIM, font(22), anchor="rs")
        if chip:          # what we are looking at, big enough for a phone
            w = d.textlength(chip, font(38, "SemiBold"))
            for j in (0, 1): (x0 := X[j] + (PW - w) // 2, d.rounded_rectangle((x0 - 24, TOP + 26, x0 + w + 24, TOP + 90), 12, fill=BG), d.text((x0, TOP + 58), chip, INK, font(38, "SemiBold"), anchor="lm"))
        for j, on, t, c in ((0, bad, "wrong bowl", BAD), (1, good, "correct bowl", GOOD)):
            if on: d.text((X[j] + PW - 8, TOP + PH + 48), t, c, font(40, "SemiBold"), anchor="rm"); d.rectangle((X[j], TOP, X[j] + PW - 1, TOP + PH - 1), outline=c, width=8)
        f.add(im, k)
    pic = lambda i: [Image.open(P[j][i]).convert("RGB") for j in (0, 1)]; real = f"simulation  ·  one table  ·  ring added for viewers  ·  {speed:g}x speed"
    for i, t in enumerate(T if part in (0, 1) else []): page(pic(i), real, t >= bad_at, t >= last or i == n, 1 if i < n else int(hold * FPS))
    for i in np.linspace(n, 0, 14).astype(int) if part in (0, 1) else []: page(pic(i), "", chip="rewind")
    if part in (0, 2):          # the model's own numbers for the imagined video, main camera: 4 moments x 48 channels of 10 x 10, one pixel per number. Hard cuts, nothing is blended
        A = [np.load(f"{films}/latent_{q}_{k}.npy").astype(np.float32) for k in ("original", "trained")]
        def static(a):
            t = a[:, 1:, :, :10][..., ::-1].transpose(1, 0, 2, 3).reshape(12, 16, 10, 10).transpose(0, 2, 1, 3).reshape(120, 160); im = Image.new("RGB", (PW, PH), BG); im.paste(Image.fromarray(((t + 2.5) / 5 * 255).clip(0, 255).astype(np.uint8)).resize((800, 600), Image.NEAREST), ((PW - 800) // 2, 140)); return im
        for st in range(9): page([static(a[st]) for a in A], "", chip="starting noise" if st == 0 else f"flow-matching step {st} of 8", k=int((.9 if st == 0 else .17 if st < 6 else .27) * FPS))
    L = [(d, i) for d in decisions for i in range(17)]; K = int(film * FPS)
    for i in range(K if part in (0, 2) else 0): d, fr = L[min(int(i * len(L) / K), len(L) - 1)]; page([dream(j, d, 8, fr) for j in (0, 1)], "", chip="imagined by the model, 160 x 160 pixels", k=1 if i < K - 1 else 12)
    if part in (1, 2): return f.close()
    back = []; tw, th = 92, 85; r, g, many = scores; tables = sorted({int(x.split("_")[0]) for x in os.listdir(tiles_at)}); G = int(np.ceil(len(tables) ** .5)); assert len(tables) == many
    for kind, want in (("original", r), ("trained", g)):
        im = Image.new("RGB", (PW, PH), BG); won = 0
        for c, t in enumerate(tables): z = np.load(f"{tiles_at}/{t}_{kind}.npz"); ok = bool(z["ok"]); won += ok; p = Image.open(io.BytesIO(z[f"arr_{len(z.files) - 3}"].tobytes())).convert("RGB"); im.paste(Image.blend(p, Image.new("RGB", p.size, GOOD if ok else BAD), .45).resize((tw - 4, th - 4)), ((PW - G * tw) // 2 + c % G * tw + 2, (PH - G * th) // 2 + c // G * th + 2))
        assert won == want, (kind, won, want); back.append(Image.blend(im, Image.new("RGB", im.size, BG), .72))
    old = [dream(j, decisions[-1], 8, 16) for j in (0, 1)]; E = int(end * FPS)
    for i in range(E):
        L2 = []
        for j, v in ((0, r), (1, g)): p = Image.blend(old[j], back[j], ease(i / 9)); d = ImageDraw.Draw(p); d.text((PW // 2, PH // 2 - 10), str(round(v * ease((i - 3) / 20))), INK if j == 0 else GOOD, font(330, "Bold"), anchor="mm"); d.text((PW // 2, PH // 2 + 190), f"of {many} tables solved", INK, font(44, "Medium"), anchor="mm"); L2.append(p)
        page(L2, tag)
    f.close()
