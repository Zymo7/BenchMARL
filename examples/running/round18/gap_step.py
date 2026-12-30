"""CPU streaming reference for a single P3 episode batch. Reset with state=None."""

import torch
from benchmarl.models.navigation_memory import bounded_write
from .gap_explore import X, CHECK, head, load, inputs, readout, rp, setup


class GapRisk:
    def __init__(self, seed, mode="dynamic"):
        assert mode in ("static", "dynamic")
        self.mode = mode
        self.base = load("E0", seed)
        self.m = load("E2", seed)
        state = torch.load(X / f"{mode}-{seed}.pt", weights_only=True)
        self.net = head(state["0.weight"].size(1))
        self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def step(self, raw, state=None):
        m = self.m
        rays = 1 - raw[:, 20:52]
        dist = rays.unflatten(-1, (8, 4)).amin(-1)
        key = torch.nn.functional.normalize(m.key(raw[:, :16]).tanh(), dim=-1, eps=1e-4)
        if state is None:
            state = (
                dist,
                dist,
                rays,
                rays,
                dist,
                torch.zeros_like(key),
                raw.new_zeros(len(raw), 16, 8),
            )
        prev, prev2, r1, r2, forecast, p, w = state
        base = self.base(
            dict(raw=raw[None], dist=dist[None], prev=prev[None], prev2=prev2[None])
        )[0]
        e = ((dist - forecast) / 0.1).clamp(-2, 2)
        q = raw[:, 60:68]
        ctx = torch.stack([e.abs(), dist, q, raw[:, 68:76], raw[:, 52:60]], -1)
        keep, rate = (m.gates(ctx) + m.bias).sigmoid().unbind(-1)
        inc = p[:, :, None] * (rate * (q > 0) * e)[:, None]
        w = bounded_write(w * keep[:, None], torch.ones_like(rate), inc.clamp(-1, 1))
        read = (w * key[:, :, None]).sum(1)
        forecast = (dist + 0.1 * (base[..., 0] + m.gain[0] * read)).clamp(0, 1)
        x, h, g, b, risk = readout(raw, base, dist, read, m, [rays, r1, r2])
        if self.mode == "static":
            b, h = g, torch.zeros_like(h)
        gap = (b + 0.02 * self.net(torch.cat([x, h], -1)).flatten()).clamp(0, 0.5)
        return gap, risk[:, 1], (dist, prev, rays, r1, forecast, key, w)


@torch.no_grad()
def audit(s):
    d, z = rp.data((CHECK[0], s, 6))
    z = {k: v[:80, :64] for k, v in z.items()}
    x, h, g, b, risk = inputs(z, load("E2", s))
    for mode in ["dynamic", "static"]:
        model = GapRisk(s, mode)
        state = None
        traces = []
        for row in z["raw"]:
            gap, r, state = model.step(row, state)
            traces.append(torch.stack([gap, r], -1))
        if mode == "static":
            b, h = g, torch.zeros_like(h)
        ref = torch.stack(
            [
                (b + 0.02 * model.net(torch.cat([x, h], -1)).squeeze(-1)).clamp(0, 0.5),
                risk[..., 1],
            ],
            -1,
        )
        actual = torch.stack(traces)
        torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
        print(s, mode, float((actual - ref).abs().max()), flush=True)


if __name__ == "__main__":
    setup()
    for seed in range(3):
        audit(seed)
