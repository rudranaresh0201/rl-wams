"""LoRN's noise steering (Algorithm 1, lines 5-7).   Written by Claude.
N = how many numbers the imagined video's noise has (38,400 for us), r = how many the actor picks (32), B = robots at once."""
import math, torch


def make_P(N, r, seed=0):
    """The fixed random matrix, shape [N, r]. Its r columns are perpendicular and each has length 1. Made once, never trained."""
    random = torch.randn(N, r, generator=torch.Generator().manual_seed(seed))      # r random directions in the huge noise space
    return torch.linalg.qr(random).Q                                                # QR straightens them: perpendicular, length 1


def steer(u, eps, P, alpha=1.0, rho=0.3):          # 1.0 and 0.3 are the paper's settings for our model
    """u: [B, r] from the actor, eps: [B, N] fresh Gaussian noise, returns z: [B, N]."""
    N, r = P.shape
    size = u.norm(dim=1, keepdim=True)                                              # 1. how long is the actor's output
    s = alpha * (size / (rho * math.sqrt(r))).clamp(max=1)                          # 2. how strongly to steer, 0 to 1
    d = (u / (size + 1e-8)) @ P.T                                                   # 3. which way, as a direction of length 1 in noise space
    return (1 - s**2).sqrt() * eps + s * math.sqrt(N) * d                           # 4. mix: the total size stays that of normal noise
