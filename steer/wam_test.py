"""wam_test.py GPU_SHARD MINUTES [MODEL] [WORKERS] [MAXSTEPS]
Step 1: can Cosmos3-Edge (4.6B world-action model) run on a free Kaggle T4, and is its imagination worth steering?
A) seconds per decision for each precision and number of sampling steps
B) keep one noise fixed, change the other: do the actions care about the imagined video's noise?
C) 10 tries on a task it was trained on, then tasks it was NOT trained on. Results go to tries_*.jsonl"""
import os, sys, json, time, fcntl; os.environ.setdefault("MUJOCO_GL", "egl"); os.environ["MPLBACKEND"] = "Agg"
import numpy as np, multiprocessing as mp
MAXS = {"libero_object": 270, "libero_90": 400}
KNOWN = [("libero_object", 1)]; NEW = [("libero_90", 57), ("libero_90", 47), ("libero_90", 19), ("libero_90", 56)]

def worker(pipe):
    import torch; torch.set_num_threads(1)
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation
    env = cur = None
    while (m := pipe.recv()) is not None:
        if m[0] == "reset":
            _, suite, task, k = m
            if cur != (suite, task):
                if env is not None: env.close()
                env = LiberoEnv(benchmark.get_benchmark_dict()[suite](), task, suite, obs_type="pixels_agent_pos"); cur = (suite, task)
            env.init_state_id = k; o, _ = env.reset(seed=k); done, t = False, 0; last = canonical_observation(o); pipe.send((last, done, t))
        else:                                   # a whole chunk of actions at once
            film = []
            for x in m[1]:
                if done or t >= m[2]: break
                o, _, _, _, info = env.step(x); t += 1; last = canonical_observation(o); done = bool(info["is_success"])
                if m[3] and t % 4 == 0: film.append(last["observation.images.image"])
            pipe.send((last, done, t, film))

class Brain:
    def __init__(self, model, dev, cfg_edit=None):
        import torch; self.t = torch; self.dev = dev
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3EdgePolicy, FlowState
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.cosmos3.processor_cosmos3 import make_cosmos3_libero_pre_post_processors
        c = PreTrainedConfig.from_pretrained(model); c.device = dev; c.dtype = torch.bfloat16; c.gradient_checkpointing = False; c.save_predicted_video = True
        if cfg_edit: cfg_edit(c)
        if cfg_edit: self.p = Cosmos3EdgePolicy(c).to(dev).eval()                 # laptop rehearsal: random tiny model
        else:
            lock = open("/tmp/load.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)      # one copy at a time, or 30 GB of RAM runs out
            names = [n for n in dir(torch.nn.init) if n.endswith("_") and not n.startswith("_")]; old = {n: getattr(torch.nn.init, n) for n in names}
            for n in names: setattr(torch.nn.init, n, lambda x, *a, **k: x)        # no throwaway starting values, every weight comes from the file
            try: self.p = Cosmos3EdgePolicy.from_pretrained(model, config=c, strict=True)
            finally: [setattr(torch.nn.init, n, f) for n, f in old.items()]; fcntl.flock(lock, fcntl.LOCK_UN)
        self.pre, self.post = make_pre_post_processors(policy_cfg=c, pretrained_path=model, preprocessor_overrides={"device_processor": {"device": dev}}, postprocessor_overrides={"device_processor": {"device": dev}})
        self.toenv = make_cosmos3_libero_pre_post_processors()[1]; self.seeds = None; m = self.p.model; add = m.add_noise
        def add_noise(clean, noise, vs, as_, plan):                               # separate seeds for the imagined video and for the actions
            if self.seeds:
                G = lambda s: torch.Generator(self.dev).manual_seed(int(s)); v, a = self.seeds
                noise = FlowState(torch.stack([torch.randn(clean.video_latents.shape[1:], generator=G(s), device=self.dev) for s in v]),
                                  torch.stack([torch.randn(clean.actions.shape[1:], generator=G(s), device=self.dev) for s in a]))
            return add(clean, noise, vs, as_, plan)
        m.add_noise = add_noise
    def cast(self, dtype):
        for q in list(self.p.parameters()) + list(self.p.buffers()):
            if q.dtype in (self.t.float16, self.t.bfloat16): q.data = q.data.to(dtype)
    def raw(self, obs, words, steps, vs, as_):
        from lerobot.envs.utils import prepare_canonical_observation
        self.p.config.num_inference_steps = steps; self.seeds = (vs, as_)
        o = prepare_canonical_observation({q: np.stack([r[q] for r in obs]) for q in obs[0]}); o["task"] = words
        with self.t.inference_mode(): return self.p.predict_action_chunk(self.pre(o)).float()
    def commands(self, raw):
        with self.t.inference_mode(): return self.toenv({"action": self.post(raw.flatten(0, 1))})["action"].float().cpu().numpy().reshape(raw.shape[0], raw.shape[1], 7)
    def dream(self, latents):
        with self.t.inference_mode(): return self.p.decode_predicted_latents(latents).numpy()

def gif(path, frames):
    from PIL import Image; F = [Image.fromarray(np.asarray(f)) for f in frames]
    if F: F[0].save(path, save_all=True, append_images=F[1:], duration=100, loop=0)

def main(sh, mins, model, W, cap, cfg_edit=None, plan=((("bf16", 30), ("fp16", 30), ("fp16", 15), ("fp16", 8), ("fp16", 5)))):
    T0 = time.time(); ctx = mp.get_context("fork"); P = []
    for _ in range(W): a, b = ctx.Pipe(); q = ctx.Process(target=worker, args=(b,), daemon=True); q.start(); b.close(); P.append(a)
    def get(a):
        if not a.poll(600): raise RuntimeError("a simulator has been silent for 10 minutes")
        return a.recv()
    from libero.libero import benchmark
    say = lambda s, t: benchmark.get_benchmark_dict()[s]().get_task(t).language
    import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"; D = {"bf16": torch.bfloat16, "fp16": torch.float16}
    B = Brain(model, dev, cfg_edit); mem = lambda: torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0
    print(f"MODEL loaded on {dev} in {time.time()-T0:.0f}s, GPU memory {mem():.1f} GB", flush=True)
    def reset(task, ks):
        for a, k in zip(P, ks): a.send(("reset", *task, k))
        return [get(a) for a in P[:len(ks)]]
    # A) speed. The same noise every time, so any change in the actions comes from the setting itself
    R = reset(KNOWN[0], range(W)); obs = [r[0] for r in R]; words = [say(*KNOWN[0])] * W; ref = None; cost = {}
    for prec, n in plan:
        B.cast(D[prec]); B.raw(obs, words, 2, range(W), range(W)); 
        if dev == "cuda": torch.cuda.synchronize()
        t = time.time(); x = B.raw(obs, words, n, range(W), range(W)).cpu(); dt = time.time() - t; ref = x if ref is None else ref; ok = bool(torch.isfinite(x).all())
        cost[prec, n] = (dt, float((x - ref).abs().mean()), ok); print(f"SPEED {prec} {n} steps: {dt:.1f}s for {W} robots = {W/dt:.2f} decisions/s | moved {cost[prec,n][1]:.3f} from reference (action spread {float(ref.std()):.2f}) | finite {ok} | {mem():.1f} GB", flush=True)
    last = plan[-1][0]; safe = cost[last, 30][2] and cost[last, 30][1] < 0.05 if (last, 30) in cost else True
    prec = last if safe else plan[0][0]; B.cast(D[prec]); print(f"USING {prec}", flush=True)
    # B) which noise do the actions listen to?
    for task in (KNOWN[0], NEW[0]):
        o = reset(task, [0])[0][0]; w = say(*task); S = {}
        for name, f in (("video", lambda i: (100 + i, 7)), ("action", lambda i: (7, 100 + i))):
            X = []
            for i in range(0, 8, W): z = [f(j) for j in range(i, i + W)]; X.append(B.raw([o] * W, [w] * W, 8, [q[0] for q in z], [q[1] for q in z]).cpu())
            S[name] = float(torch.cat(X).std(0).mean())
        print(f"NOISE '{w}': actions move {S['video']:.4f} when the video noise changes, {S['action']:.4f} when the action noise changes, ratio {S['video']/max(S['action'],1e-9):.1f}", flush=True)
    # C) tries. GPU 0 uses 30 sampling steps on the known task, GPU 1 uses 8, on the same 10 starts. New tasks: 8 steps, different starts per GPU
    jobs = [(KNOWN[0], 30 if sh == 0 else 8, list(range(i, min(i + W, 10)))) for i in range(0, 10, W)]
    jobs += [(t, 8, list(range(10 * sh + i, 10 * sh + min(i + W, 10)))) for i in range(0, 10, W) for t in NEW]
    out = f"tries_{sh}.jsonl"; have = {(r["suite"], r["task"], r["steps"], r["start"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); longest = 0
    for n_job, (task, n, ks) in enumerate(jobs):
        if all((*task, n, k) in have for k in ks): continue
        if (time.time() - T0 + longest) / 60 > mins: print("TIME UP, rerun to continue", flush=True); break
        t = time.time(); R = reset(task, ks); A = P[:len(ks)]; w = say(*task); lim = min(cap, MAXS[task[0]]); d = 0; think = 0; keep = ks[0] % 10 == 0; film, dreams = [], []
        while not all(r[1] or r[2] >= lim for r in R):
            u = time.time(); s = [1000 * k + d for k in ks]; C = B.commands(B.raw([r[0] for r in R], [w] * len(A), n, s, [q + 500000 for q in s])); think += time.time() - u; d += 1
            if keep: dreams.append(B.p.last_predicted_latents[:1].clone())
            for a, c in zip(A, C): a.send(("chunk", c, lim, keep))
            R = [get(a) for a in A]; film += R[0][3]
        with open(out, "a") as f:
            for k, r in zip(ks, R): f.write(json.dumps({"suite": task[0], "task": task[1], "words": w, "steps": n, "start": k, "ok": r[1], "len": r[2]}) + "\n")
        longest = max(longest, time.time() - t); print(f"DONE {task[0]} {task[1]} '{w}' {n} sampling steps: {sum(r[1] for r in R)}/{len(R)} | {time.time()-t:.0f}s, thinking {think:.0f}s, {d} decisions", flush=True)
        if keep:
            tag = f"{task[0]}_{task[1]}_{n}_{ks[0]}_{'ok' if R[0][1] else 'fail'}"; gif(f"real_{tag}.gif", film)
            try: gif(f"dream_{tag}.gif", np.concatenate([B.dream(z)[::4] for z in dreams]))
            except Exception as e: print("could not draw the dream:", repr(e)[:150], flush=True); torch.cuda.empty_cache()
    for a in P: a.send(None)

if __name__ == "__main__":
    a = sys.argv[1:]; main(int(a[0]), float(a[1]), a[2] if len(a) > 2 else "lerobot/Cosmos3-Edge-Policy-LIBERO", int(a[3]) if len(a) > 3 else 2, int(a[4]) if len(a) > 4 else 999)
