"""learn.py MINUTES      The student: reads finished tries from RUN/buf, trains the actor and critics, hands the actor back through RUN/actor.pt."""
import os, sys, copy, json, time; import numpy as np, torch; from rl_core import SAC
torch.set_num_threads(1)          # the simulators need the CPU cores. Many threads fighting over them made one update 60 times slower
RUN = os.environ.get("RUN", "/kaggle/working/run"); g = lambda k, d: int(os.environ.get(k, d))
WARM, KEEP, BATCH, PER, WIDTH, CRITICS = g("WARM", 1000), g("KEEP", 1900), g("BATCH", 768), 2, g("WIDTH", 512), g("CRITICS", 10)      # the paper's settings; warm-up shortened, we have 4 robots and not 12

def main(mins):
    T0 = time.time(); os.makedirs(f"{RUN}/buf", exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(1 + 100 * g("RUNID", 0)); S = SAC(dev, width=WIDTH, n=CRITICS, bonus_in_target=bool(g("BONUS", 0))); D = []; seen = set(); n = done = 0; M = []; saved = kept = 0; keep = KEEP; LATER, SWITCH = g("LATER", KEEP), g("SWITCH", 0)          # the first training remembered 1,900 choices for its first 294 tries, then 20,000. The repeat copies that
    if os.path.exists(f"{RUN}/learner.pt"): d = torch.load(f"{RUN}/learner.pt", map_location=dev); S.load(d["sac"]); done = d["updates"]; print(f"LEARN continues after {done} updates, memory {KEEP}", flush=True)
    step = done // 3000; log = open(f"{RUN}/learn.jsonl", "a"); tens = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    def put(path, x): torch.save(x, path + ".tmp"); os.replace(path + ".tmp", path)
    def habit(eye, actor):
        """The network's average pick per choice number, same strength: its blindfolded copy. Also how much the pick differs between tables (paper C.5: 0 = never)."""
        U = []; unit = lambda x: x / x.norm(dim=1, keepdim=True)
        for f in sorted(seen):
            e = np.load(f"{RUN}/buf/{f}")
            with torch.no_grad(): U.append(actor(eye({"latent": torch.as_tensor(e["view"]).to(dev).float(), "joints": tens(e["joints"])}), best=True)[0].cpu())
        X = [torch.stack([u[k] for u in U if len(u) > k]) for k in range(max(map(len, U)))]; M = [unit(x).mean(0) for x in X]
        return torch.stack([x.mean(0) / x.mean(0).norm() * x.norm(dim=1).mean() for x in X]), {k: round(1 - float(M[k].norm())**2, 2) for k in (0, 1, 2, 4, 8, 16) if k < len(M)}
    def share(**more): put(f"{RUN}/actor.pt", {"eye": S.eye.state_dict(), "actor": S.actor.state_dict(), "updates": done, **more})
    def read():
        nonlocal n, D, keep
        if keep < LATER and len(seen) >= SWITCH: keep = LATER; seen.clear(); n = 0; D = []; print(f"LEARN memory grows from {KEEP} to {LATER} choices, after {done} updates", flush=True)          # read all tries again
        again = done > 0 and not seen          # the first look after continuing: old tries, already judged last time
        for f in sorted(set(os.listdir(f"{RUN}/buf")) - seen, key=lambda f: (f.split("_")[1], f)):          # in the order they were played. File dates do not survive a new session
            seen.add(f); e = np.load(f"{RUN}/buf/{f}"); v, j, u, ok = torch.as_tensor(e["view"]), tens(e["joints"]), tens(e["u"]), bool(e["ok"]); T = len(u); n += T
            if done and not again:                                # honesty check: what did the critics promise at the first decision, and what happened?
                with torch.no_grad(): q = S.critics(S.eye({"latent": v[:1].to(dev).float(), "joints": j[:1]}), u[:1]).mean().item()
                log.write(json.dumps({"n": n, "updates": done, "promised": q, "got": S.gamma**(T - 1) if ok else 0.0, "ok": ok}) + "\n"); log.flush()
            D += [(v[i], j[i], u[i], 0.0, v[i + 1], j[i + 1]) for i in range(T - 1)]
            if ok: D.append((v[-1], j[-1], u[-1], 1.0, v[-1], j[-1]))      # success ends the story. A try that ran out of time drops its last step: we never saw what came next
        D = D[-keep:]
    while (time.time() - T0) / 60 < mins:
        read(); over = all(os.path.exists(f"{RUN}/done_{i}") for i in range(g("GPUS", 2)))
        if n < WARM or not D: time.sleep(1); 
        else:
            if not done: S.set_norm(torch.stack([d[1] for d in D])); print(f"LEARN warm-up over: {n} decisions, {sum(d[3] for d in D):.0f} successes in memory", flush=True)
            todo = min(PER * n - done, 200)
            for _ in range(max(todo, 0)):
                b = [D[i] for i in torch.randint(len(D), (BATCH,)).tolist()]; x = [torch.stack([d[k] for d in b]).to(dev).float() for k in (0, 1, 2, 4, 5)]; ok = tens([d[3] for d in b])
                M.append(S.update({"latent": x[0], "joints": x[1]}, x[2], ok, ok, {"latent": x[3], "joints": x[4]})); done += 1
            if todo > 0 and time.time() - saved > 20: share(); saved = time.time()
            if len(M) >= 500: m = {k: round(float(np.mean([a[k] for a in M])), 4) for k in M[0]}; M = []; print(f"LEARN {n} decisions, {done} updates, {sum(d[3] for d in D):.0f} successes in memory, {m}", flush=True); assert all(np.isfinite(v) for v in m.values()), m
            if done // 3000 > step: step = done // 3000; put(f"{RUN}/actor_{done}.pt", {"eye": S.eye.state_dict(), "actor": S.actor.state_dict(), "updates": done})          # keep older versions, in case it gets worse
            if time.time() - kept > 300: put(f"{RUN}/learner.pt", {"sac": S.state(), "updates": done}); kept = time.time()
            if todo <= 0:
                if over: break
                time.sleep(.5)
    if done:
        B, sp = habit(S.eye, S.actor); share(blind=B); print(f"LEARN how much the pick differs between tables, by choice number (0 = never): now {sp}", flush=True)
        if os.path.exists(f"{RUN}/old.pt"): o = torch.load(f"{RUN}/old.pt", map_location=dev); E2, A2 = copy.deepcopy(S.eye), copy.deepcopy(S.actor); E2.load_state_dict(o["eye"]); A2.load_state_dict(o["actor"]); print(f"LEARN the same for the older network: {habit(E2, A2)[1]}", flush=True)
        put(f"{RUN}/learner.pt", {"sac": S.state(), "updates": done})
    open(f"{RUN}/final", "w").close(); print(f"LEARN finished: {n} decisions, {done} updates", flush=True)

if __name__ == "__main__": main(float(sys.argv[1]))
