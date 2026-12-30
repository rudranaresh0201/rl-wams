"""play.py GPU TRAIN_MINUTES TOTAL_MINUTES
The robots. First they collect experience with the current actor while learn.py trains it next door; then trained actor and original model
play the same new starts. Everything goes through files in RUN, so a crash or a new session can continue."""
import os, sys, json, time, itertools; import numpy as np, multiprocessing as mp
import wam_test as W
SUITE, TASK, LIM, STEPS, LIFT = "libero_90", 13, 400, 8, 0.04
SHAPE, N, r, P_SEED = (48, 5, 10, 20), 48 * 4 * 10 * 20, 32, 1234
RUN = os.environ.get("RUN", "/kaggle/working/run")

RUNID = int(os.environ.get("RUNID", 0))          # 0 = the first training. 1 = the repeat: other random start weights, other tables, same settings

def worker(pipe):                                   # one simulator; starts are drawn at random from the task's own start areas, fixed by the seed
    import torch; torch.set_num_threads(1)
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation
    env = LiberoEnv(benchmark.get_benchmark_dict()[SUITE](), TASK, SUITE, obs_type="pixels_agent_pos", init_states=False)
    e = lambda: env._env.env; high = lambda: {n: float(e().sim.data.body_xpos[e().obj_body_id[n]][2]) for n in e().objects_dict}
    S = None          # STATES=1: every simulator state of a try is kept, so it can be drawn again later, sharper and from other angles. A problem here must never stop the exam
    def keep(tag=None):
        nonlocal S
        try:
            if tag: S = [tag, [], e().sim.model.body_pos.copy(), e().sim.model.body_quat.copy()]
            if S: S[1].append(np.asarray(e().sim.get_state().flatten(), np.float32))
        except Exception as x: S = None; print("states not kept:", repr(x)[:120], flush=True)
    def store(ok):
        nonlocal S
        try:
            if S: os.makedirs(f"{RUN}/states", exist_ok=True); np.savez_compressed(f"{RUN}/states/{S[0]}.npz", states=np.stack(S[1]), body_pos=S[2], body_quat=S[3], ok=ok)
        except Exception as x: print("states not saved:", repr(x)[:120], flush=True)
        S = None
    while (m := pipe.recv()) is not None:
        if m[0] == "reset": o, _ = env.reset(seed=m[1]); S = None; keep(f"{m[1]}_{m[2]}") if len(m) > 2 and os.environ.get("STATES") == "1" else None; ok, t = False, 0; last = canonical_observation(o); h0 = high(); up = []; pipe.send((last, ok, t, up, e().parsed_problem["goal_state"][0][1], []))
        else:
            film = []
            for x in m[1]:
                if ok or t >= LIM: break
                o, _, _, _, info = env.step(x); t += 1; last = canonical_observation(o); ok = bool(info["is_success"]); up += [n for n, h in high().items() if h - h0[n] > LIFT and n not in up]
                if S: keep()
                if m[2] and t % 8 == 0: film.append(last["observation.images.image"])
            if ok or t >= LIM: store(ok)
            pipe.send((last, ok, t, up, e().parsed_problem["goal_state"][0][1], film))

class Pilot:                                        # decides the starting noise of the imagined video, for every robot, at every decision
    def __init__(self, dev):
        import torch; from my_noise import make_P, steer; from rl_core import Eye, Actor
        self.t, self.dev, self.steer, self.P = torch, dev, steer, make_P(N, r, P_SEED).to(dev); w = int(os.environ.get("WIDTH", 512)); torch.manual_seed(100 * RUNID)
        mk = lambda: (e := Eye().to(dev), Actor(e.size, r, w).to(dev)); self.new, self.net = mk(), mk(); self.version = -1; self.seen = 0; self.blind = None; self.past = None
        if os.path.exists(f"{RUN}/old.pt"): self.past = mk(); d = torch.load(f"{RUN}/old.pt", map_location=dev); [n.load_state_dict(d[k]) for n, k in zip(self.past, ("eye", "actor"))]          # the network from the run before
    def refresh(self):
        f = f"{RUN}/actor.pt"
        if os.path.exists(f) and (m := os.stat(f).st_mtime_ns) != self.seen: d = self.t.load(f, map_location=self.dev); [n.load_state_dict(d[k]) for n, k in zip(self.net, ("eye", "actor"))]; self.version, self.seen, self.blind = d["updates"], m, d.get("blind")
    def attach(self, brain):                        # the model already holds the current camera view (first latent frame) when it asks for noise
        m = brain.p.model; mix = type(m).add_noise
        def add_noise(clean, noise, vs, as_, plan):
            noise.video_latents = self.video(clean.video_latents[:, :, 0].float()); noise.actions = self.t.stack([self.draw(clean.actions.shape[1:], 500000000 + s) for s in self.seeds()]).to(clean.actions.dtype)
            return mix(m, clean, noise, vs, as_, plan)
        m.add_noise = add_noise
        if os.environ.get("STATES") == "1":          # for the video: the picture after every cleaning step, noise first. It only looks, the result stays the same
            whole = m.sample
            def sample(velocity_fn, x):
                want = [i for i, e in enumerate(self.E) if e.get("keep") and e["kind"] in ("trained", "original") and len(e["u"]) < 12]
                if not want: return whole(velocity_fn, x)
                S = []; look = lambda y: S.append(y.video_latents[want].detach().half().cpu().numpy())
                def velocity(y, when): look(y); return velocity_fn(y, when)
                out = whole(velocity, x); look(out); [self.E[i].setdefault("steps", []).append(np.stack([s[n] for s in S])) for n, i in enumerate(want)]; return out
            m.sample = sample
    def seeds(self): return [e["seed"] * 1000 + len(e["u"]) for e in self.E]
    def draw(self, shape, seed): return self.t.randn(shape, generator=self.t.Generator(self.dev).manual_seed(int(seed)), device=self.dev)
    def video(self, view):
        with self.t.autocast(self.dev, enabled=False): return self.video_(view)      # full precision for the small networks
    def video_(self, view):
        t = self.t; assert view.shape[1:] == (48, 10, 20), view.shape; joints = t.tensor(np.stack([e["obs"]["observation.state"] for e in self.E]), dtype=t.float32, device=self.dev).reshape(len(self.E), -1); o = {"latent": view, "joints": joints}
        full = t.stack([self.draw(SHAPE, 9000000 + int(e["kind"][5:]) if e["kind"].startswith("fixed") else s) for e, s in zip(self.E, self.seeds())]); eps = full[:, :, 1:].flatten(1); z, u = eps.clone(), t.zeros(len(self.E), r, device=self.dev)
        with t.no_grad():
            for i, e in enumerate(self.E):          # "original" and "fixedK" keep their own noise, the others are steered
                k = e["kind"]; oi = {q: v[i:i + 1] for q, v in o.items()}
                if k == "explore": u[i] = self.net[1](self.net[0](oi))[0] if self.version >= 0 else t.rand(r, device=self.dev) * 2 - 1
                elif k == "trained": u[i] = self.net[1](self.net[0](oi), best=True)[0]
                elif k == "old": u[i] = self.past[1](self.past[0](oi), best=True)[0]
                elif k == "untrained": u[i] = self.new[1](self.new[0](oi))[0]
                elif k == "test": u[i] = e["force"]
                elif k.startswith("code"): u[i] = t.rand(r, generator=t.Generator().manual_seed(77000 + int(k[4:]))).to(self.dev) * 2 - 1          # one fixed steering for the whole try
                elif k == "blind": u[i] = self.blind[min(len(e["u"]), len(self.blind) - 1)].to(self.dev)          # the trained habit without looking at the scene
                if k in ("explore", "trained", "untrained", "test", "blind", "old") or k.startswith("code"): z[i] = self.steer(u[i:i + 1], eps[i:i + 1], self.P)[0]
        self.last = [x.cpu().numpy() for x in (view.half(), joints, u)]; self.size = float((z.norm(dim=1) / N**.5).mean())
        return t.cat([full[:, :, :1], z.view(-1, 48, 4, 10, 20)], 2)
    def think(self, brain, E, words):
        self.E = E; return brain.commands(brain.raw([e["obs"] for e in E], [words] * len(E), STEPS, [0] * len(E), [0] * len(E))), self.last

def play(brain, pilot, P, get, words, jobs, end, until):
    """Keeps every robot busy: as soon as one try ends, that robot starts the next."""
    live = [None] * len(P)
    def new(i):
        live[i] = None
        if time.time() < until and (j := next(jobs, None)) is not None: P[i].send(("reset", j[1], j[0])); live[i] = {"kind": j[0], "seed": j[1], "obs": get(P[i])[0], "view": [], "joints": [], "u": [], "moves": [], "dream": [], "film": [], "t0": time.time(), "version": pilot.version, "keep": len(j) > 2 and j[2]}
    for i in range(len(P)): new(i)
    while any(live):
        ix = [i for i, e in enumerate(live) if e]; E = [live[i] for i in ix]; pilot.refresh(); C, last = pilot.think(brain, E, words)
        Z = getattr(getattr(brain, "p", None), "last_predicted_latents", None)          # what the model imagined, kept for the filmed tries
        for n, e in enumerate(E):
            if e["keep"] and Z is not None: e["dream"].append(Z[n].half().cpu().numpy())
        for i, c, e in zip(ix, C, E): P[i].send(("chunk", c, e["keep"])); e["moves"].append(np.asarray(c, np.float32))
        for n, (i, e) in enumerate(zip(ix, E)):
            e["obs"], ok, t, up, goal, film = get(P[i]); [e[k].append(x[n]) for k, x in zip(("view", "joints", "u"), last)]; e["film"] += film
            if ok or t >= LIM: end(e, ok, t, up, goal); new(i)

def codes(gpu, brain, pilot, P, get, words, note, until):
    """First CODES fixed steerings on the same STARTS new starts, to find the best one. Then that one, the original model and the RIVALS on STARTS2 other new starts."""
    rivals = [k for k in os.environ.get("RIVALS", "").split(",") if k]; first = int(os.environ.get("SEED2", 600)); pilot.refresh(); n, m, m2 = (int(os.environ.get(k, v)) for k, v in (("CODES", 8), ("STARTS", 20), ("STARTS2", 40))); os.makedirs(f"{RUN}/buf_codes", exist_ok=True)
    def stage(name, kinds, seeds):
        f = open(f"{RUN}/{name}_{gpu}.jsonl", "a"); had = {(json.loads(l)["kind"], json.loads(l)["seed"]) for l in open(f.name)}; score = {}; print(f"EVAL {name}: {kinds} on {len(seeds)} starts", flush=True)
        def end(e, ok, t, up, goal):
            note(f, e, ok, t, up, goal); score.setdefault(e["kind"], []).append(ok); np.savez(f"{RUN}/buf_codes/{name}_{e['seed']}_{e['kind']}.npz", **({"view": np.stack(e["view"])} if name == "codes" else {}), joints=np.stack(e["joints"]), u=np.stack(e["u"]), moves=np.stack(e["moves"]), ok=ok)          # moves: enough to film the same try again later, sharper
            if e["dream"]: np.save(f"{RUN}/dream_{name}_{e['seed']}_{e['kind']}.npy", np.stack(e["dream"]))
            if e["film"]: W.gif(f"{RUN}/{name}_{e['seed']}_{e['kind']}_{'ok' if ok else 'fail'}.gif", e["film"])
            if sum(map(len, score.values())) % 10 == 0: print(f"EVAL {name}", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(score.items())}, flush=True)
        play(brain, pilot, P, get, words, ((k, s, s % 100 < (6 if name == "retest" else 2)) for s in seeds if s % 2 == gpu for k in kinds if (k, s) not in had), end, until); open(f"{RUN}/{name}_done_{gpu}", "w").close()
    stage("codes", [f"code{i}" for i in range(n)], range(500, 500 + m)); u = time.time(); G = int(os.environ.get("GPUS", 2))
    while not all(os.path.exists(f"{RUN}/codes_done_{g}") for g in range(G)) and time.time() - u < 600: time.sleep(1)
    won = {}
    for g in range(G):
        for l in open(f"{RUN}/codes_{g}.jsonl"): d = json.loads(l); won.setdefault(d["kind"], []).append(d["ok"])
    best = max(sorted(won), key=lambda k: np.mean(won[k])); print(f"EVAL best of {n}: {best}, {sum(won[best])}/{len(won[best])}. Now the fair test on new starts", flush=True)
    stage("retest", ["original", *rivals, best], range(first, first + m2))

def pictures(brain, gpu, limit=240):
    """For the video, after the exam: noise becoming the imagined film. First every cleaning step of the first decision, then the finished film of the later ones. A problem here never touches the results."""
    import glob, io, torch; from PIL import Image; u = time.time(); n = 0; F = {}
    try:
        files = [p for p in sorted(glob.glob(f"{RUN}/steps_*.npy")) if int(p.split("_")[-2]) % 2 == gpu]; todo = [(p, 0, s) for p in files for s in range(9)] + [(p, d, 8) for d in range(1, 12) for p in files]
        for p, d, s in todo:
            if time.time() - u > limit: break
            S = np.load(p, mmap_mode="r")
            if d >= len(S): continue
            for i, x in enumerate(brain.dream(torch.from_numpy(np.array(S[d, s])).float()[None])): b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=92); F.setdefault(p, {})[f"{d}_{s}_{i}"] = np.frombuffer(b.getvalue(), np.uint8)
            n += 1
    except Exception as x: print("EVAL pictures stopped, the exam is not affected:", repr(x)[:200], flush=True)
    for p, a in F.items(): np.savez(p.replace("steps_", "film_").replace(".npy", ".npz"), **a)
    print(f"EVAL pictures: {n} short films in {time.time() - u:.0f}s", flush=True)

def main(gpu, train_min, total_min, Brain=None, robots=2, model=os.environ.get("WAM_MODEL", "lerobot/Cosmos3-Edge-Policy-LIBERO")):
    T0 = time.time(); os.makedirs(f"{RUN}/buf", exist_ok=True); ctx = mp.get_context("fork"); P = []
    for _ in range(robots): a, b = ctx.Pipe(); q = ctx.Process(target=worker, args=(b,), daemon=True); q.start(); b.close(); P.append(a)
    def get(a):
        if not a.poll(600): raise RuntimeError("a simulator has been silent for 10 minutes")
        return a.recv()
    from libero.libero import benchmark; import torch; words = benchmark.get_benchmark_dict()[SUITE]().get_task(TASK).language; dev = "cuda" if torch.cuda.is_available() else "cpu"
    brain = (Brain or W.Brain)(model, dev); pilot = Pilot(dev); pilot.attach(brain)
    if dev == "cuda": brain.cast(torch.float16)
    # self-check: the same steering twice must give the same actions, another steering must change them, and the noise must keep its size
    P[0].send(("reset", 7)); o = get(P[0])[0]; F = [torch.randn(r, device=dev) for _ in range(2)]; A = []
    for f in (F[0], F[0], F[1]): C, _ = pilot.think(brain, [{"kind": "test", "seed": 1, "obs": o, "u": [], "force": f}] * robots, words); A.append(C[0])
    same, moved = float(np.abs(A[0] - A[1]).max()), float(np.abs(A[0] - A[2]).max()); print(f"MODEL ready on {dev} in {time.time()-T0:.0f}s | steering check: same {same:.5f}, other {moved:.4f}, noise size {pilot.size:.3f}", flush=True)
    if not (same < 1e-3 < moved and .97 < pilot.size < 1.03): raise RuntimeError("the steering does not reach the model")
    log = open(f"{RUN}/train_{gpu}.jsonl", "a"); n0 = len([f for f in os.listdir(f"{RUN}/buf") if f.startswith(f"g{gpu}_")]); count = itertools.count(n0); won = []
    def note(f, e, ok, t, up, goal): f.write(json.dumps({"time": time.time(), "kind": e["kind"], "seed": e["seed"], "ok": ok, "len": t, "decisions": len(e["u"]), "first": up[0] if up else None, "right_first": bool(up) and up[0] == goal, "version": e["version"], "secs": round(time.time() - e["t0"], 1)}) + "\n"); f.flush()
    def learned(e, ok, t, up, goal):
        k = next(count); tmp = f"{RUN}/tmp_{gpu}.npz"; np.savez(tmp, view=np.stack(e["view"]), joints=np.stack(e["joints"]), u=np.stack(e["u"]), ok=ok); os.replace(tmp, f"{RUN}/buf/g{gpu}_{k:06d}.npz"); note(log, e, ok, t, up, goal); won.append(ok)
        if len(won) % 10 == 0: print(f"TRAIN {len(won)} tries on this GPU, {(time.time()-T0)/60:.0f} min, last 10 solved: {sum(won[-10:])}, actor after {pilot.version} updates", flush=True)
    if os.environ.get("CODES"): codes(gpu, brain, pilot, P, get, words, note, T0 + total_min * 60); [a.send(None) for a in P]; print("ALL DONE", flush=True); return
    pilot.refresh(); play(brain, pilot, P, get, words, (("explore", 1000000 * (gpu + 1 + 2 * RUNID) + k) for k in itertools.count(n0)), learned, T0 + train_min * 60); open(f"{RUN}/done_{gpu}", "w").close()
    u = time.time()
    while not os.path.exists(f"{RUN}/final") and time.time() - u < 300: time.sleep(1)
    pilot.refresh(); ev = open(f"{RUN}/eval_{gpu}.jsonl", "a"); score = {}; print(f"EVAL starts, actor after {pilot.version} updates", flush=True)
    def judged(e, ok, t, up, goal):
        note(ev, e, ok, t, up, goal); score.setdefault(e["kind"], []).append(ok); os.makedirs(f"{RUN}/buf_test", exist_ok=True); np.savez(f"{RUN}/buf_test/{e['seed']}_{e['kind']}.npz", view=np.stack(e["view"][:1]), joints=np.stack(e["joints"]), u=np.stack(e["u"]), moves=np.stack(e["moves"]), ok=ok)
        if e["dream"]: np.save(f"{RUN}/dream_{e['seed']}_{e['kind']}.npy", np.stack(e["dream"]))
        if e.get("steps"): np.save(f"{RUN}/steps_{e['seed']}_{e['kind']}.npy", np.stack(e["steps"]))
        if e["film"]: W.gif(f"{RUN}/eval_{e['seed']}_{e['kind']}_{'ok' if ok else 'fail'}.gif", e["film"])
        if sum(map(len, score.values())) % 10 == 0:
            print("EVAL", {k: f"{sum(v)}/{len(v)}" for k, v in score.items()}, flush=True); R = {(d["kind"], d["seed"]): d["ok"] for d in map(json.loads, open(ev.name))}; T = sorted({s for _, s in R})
            print("TABLES", T[0], "to", T[-1], "step 2 |", " ".join(f"{k}:" + "".join(str(int(R[k, s])) if (k, s) in R else "-" for s in range(T[0], T[-1] + 1, 2)) for k in kinds), flush=True)          # every single result on screen: if the session is lost, the scores are not
    kinds = os.environ.get("KINDS", "original,trained").split(","); first = int(os.environ.get("TEST0", 0)); many = int(os.environ.get("TESTS", 1000)); assert "blind" not in kinds or pilot.blind is not None, "no blindfolded copy"; assert "old" not in kinds or pilot.past, "no older network"
    had = {(json.loads(l)["kind"], json.loads(l)["seed"]) for l in open(ev.name)}; play(brain, pilot, P, get, words, ((k, s, s < first + 6) for s in range(first + gpu, first + many, 2) for k in kinds if (k, s) not in had), judged, T0 + total_min * 60)
    if os.environ.get("PICTURES") == "1": pictures(brain, gpu)
    for a in P: a.send(None)
    print("ALL DONE", flush=True)

if __name__ == "__main__": main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
