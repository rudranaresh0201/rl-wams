"""The RL part of LoRN: Soft Actor-Critic that picks 32 numbers u per decision. Settings from the paper's Table 3 (Cosmos3-Edge column).
obs = the model's own latent of the current camera images [48, 10, 20] + 8 joint/gripper numbers."""
import copy, math, torch, torch.nn as nn, torch.nn.functional as F


class Eye(nn.Module):                               # small trainable encoder: images' latent + joints -> 256 numbers
    def __init__(self, ch=48, joints=8, out=256):
        super().__init__(); self.c = nn.Sequential(nn.Conv2d(ch, 64, 3, 2, 1), nn.SiLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.SiLU(), nn.Flatten(), nn.Linear(64 * 3 * 5, out), nn.LayerNorm(out), nn.Tanh()); self.size = out + joints
        self.register_buffer("mu", torch.zeros(joints)); self.register_buffer("sd", torch.ones(joints))      # set once, from the warm-up
    def forward(self, o): return torch.cat([self.c(o["latent"]), ((o["joints"] - self.mu) / self.sd).clamp(-5, 5)], 1)


class Actor(nn.Module):                             # what it sees -> a bell curve over u, squashed to -1..1
    def __init__(self, inp, r=32, width=512, layers=3):
        super().__init__(); L = []
        for i in range(layers): L += [nn.Linear(inp if i == 0 else width, width), nn.ReLU()]
        self.net = nn.Sequential(*L, nn.Linear(width, 2 * r))
    def forward(self, h, best=False):
        mean, log_std = self.net(h).chunk(2, 1); std = log_std.clamp(-5, 2).exp(); x = mean if best else mean + std * torch.randn_like(std)
        logp = (-0.5 * ((x - mean) / std)**2 - std.log() - 0.5 * math.log(2 * math.pi) - 2 * (math.log(2) - x - F.softplus(-2 * x))).sum(1)
        return torch.tanh(x), logp


class Critics(nn.Module):                           # 10 separate guesses of "how likely is success from here if I pick u?"
    def __init__(self, inp, r=32, width=512, layers=3, n=10):
        super().__init__(); d = [inp + r] + [width] * layers + [1]
        self.w = nn.ParameterList([nn.Parameter(torch.stack([nn.init.kaiming_uniform_(torch.empty(b, a), a=math.sqrt(5)).T for _ in range(n)])) for a, b in zip(d, d[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, b)) for b in d[1:]]); self.n = n
    def forward(self, h, u):
        x = torch.cat([h, u], 1).expand(self.n, -1, -1)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.w) - 1: x = F.relu(F.layer_norm(x, x.shape[-1:]))
        return x[..., 0]                            # [10, batch]


class SAC:
    def __init__(self, dev="cpu", r=32, width=512, n=10, gamma=0.99, tau=0.005, entropy_target=0.0, lr=(1e-4, 3e-4, 3e-4), bonus_in_target=False):
        self.bonus_in_target = bonus_in_target
        self.eye = Eye().to(dev); self.actor = Actor(self.eye.size, r, width).to(dev); self.critics = Critics(self.eye.size, r, width, n=n).to(dev)
        self.slow_eye, self.slow_critics = copy.deepcopy(self.eye), copy.deepcopy(self.critics)            # slow copies keep the learning target steady
        self.t = nn.Parameter(torch.tensor(math.log(math.expm1(0.008)), device=dev)); self.gamma, self.tau, self.H = gamma, tau, entropy_target
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr[0]); self.opt_c = torch.optim.Adam([*self.eye.parameters(), *self.critics.parameters()], lr[1]); self.opt_t = torch.optim.Adam([self.t], lr[2])
    def set_norm(self, joints):
        for e in (self.eye, self.slow_eye): e.mu.copy_(joints.mean(0)); e.sd.copy_(joints.std(0).clamp(min=1e-3))
    def state(self): return {k: getattr(self, k).state_dict() for k in ("eye", "actor", "critics", "slow_eye", "slow_critics", "opt_a", "opt_c", "opt_t")} | {"t": self.t.detach().cpu()}
    def load(self, d):
        for k in d:
            if k != "t": getattr(self, k).load_state_dict(d[k])
        self.t.data.copy_(d["t"].to(self.t.device))
    def temperature(self): return F.softplus(self.t).detach().clamp(min=0.005)
    @torch.no_grad()
    def act(self, o, best=False): return self.actor(self.eye(o), best)[0]
    def critic_target(self, reward, success, o2):
        """y = reward + gamma * (value of the next moment). A success ends the story; running out of time does not."""
        with torch.no_grad():
            h2 = self.slow_eye(o2); u2, logp2 = self.actor(h2)
            nxt = self.slow_critics(h2, u2).mean(0)
            if self.bonus_in_target: nxt = nxt - self.temperature() * logp2       # textbook SAC. Here it would pay for never finishing, so it is off
            else: nxt = nxt.clamp(0, 1)                                          # a chance of success is between 0 and 1
            return reward + self.gamma * (1 - success) * nxt
    def actor_loss(self, h):
        """Pick the u that the critics like, while staying a little random so it keeps exploring."""
        u, logp = self.actor(h); return (self.temperature() * logp - self.critics(h, u).mean(0)).mean(), logp
    def update(self, o, u, reward, success, o2):
        y = self.critic_target(reward, success, o2); h = self.eye(o); q = self.critics(h, u); lc = ((q - y)**2).mean(1).sum()
        self.opt_c.zero_grad(); lc.backward(); self.opt_c.step()
        la, logp = self.actor_loss(h.detach()); self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
        lt = (F.softplus(self.t) * (-logp.detach() - self.H)).mean(); self.opt_t.zero_grad(); lt.backward(); self.opt_t.step()
        with torch.no_grad():
            for a, b in ((self.slow_eye, self.eye), (self.slow_critics, self.critics)):
                for p, q_ in zip(a.parameters(), b.parameters()): p.lerp_(q_, self.tau)
        return {"critic_loss": lc.item() / self.critics.n, "q": q.mean().item(), "entropy": -logp.mean().item(), "temperature": self.temperature().item()}
