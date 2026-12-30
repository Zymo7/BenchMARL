"""Four-agent tensor implementation of the universal VMAS task for CUDA graphs.

Use the original scenario to generate the maps. Only the four specified layouts,
normal actuation, 32 rays, three scans and a 200 step time limit are supported.
"""

import hashlib
import json
from pathlib import Path

import torch
from benchmarl.environments.vmas._universal_navigation import Scenario

ROOT = Path(__file__).resolve().parents[2] / "outputs/HAN研究/14_避障与避碰"
SPLITS = dict(val=142107, test=142909, confirm=146093, unseen=148711)
REWARDS = dict(R00=(3, 0.03), R10=(5, 0.03), R01=(3, 0.06), R11=(5, 0.06))
BRANCHES = (
    "HA0",
    "HA1",
    "HB0",
    "HB1",
    "HC0",
    "HC1",
    "FF0",
    "FF1",
    "GRU0",
    "GRU1",
    "Joint",
    "Lag3",
)
POINTS = (32, *range(64, 733, 64), 544, 733)


def scenario(count, heldout=False, geometry_only=False):
    s = Scenario()
    s.env_make_world(
        count,
        torch.device("cpu"),
        n_agents=4,
        layout="mixed",
        rays=32,
        history=3,
        heldout=heldout,
        three_step_cost=0.02,
        first_contact_cost=1.5,
    )
    if geometry_only:
        # During map generation scans are discarded. Recompute them on the device.
        s.scan = lambda agent: s.scans[:, 0, -1]
    return s


def geometry(s):
    def positions(entities):
        return torch.stack([a.state.pos for a in entities], 1).flatten(1)

    assert s.layout_index.max() < 4 and not s.kind.any()
    return torch.cat(
        [
            s.layout_index[:, None],
            positions(s.world.agents),
            positions(s.goals),
            positions(s.obstacles[:4]),
            s.phase_offset[:, None],
            s.speed[:, None],
            s.rotation[:, 1],
        ],
        1,
    )


def generate(name):
    train = name.startswith("train")
    seed = 141001 + int(name[-1]) if train else SPLITS[name]
    count = 2048 if train else (128 if name == "val" else 512)
    s = scenario(count, name == "unseen", True)
    torch.manual_seed(seed)
    parts = []
    for _ in range(32 if train else 1):
        if train:
            s.fixed_layouts = torch.randint(4, (count,))
        else:
            s.set_evaluation_layouts(("static", "moving"))
        s.env_reset_world_at(None)
        parts.append(geometry(s))
    return torch.cat(parts)


def prepare():
    out = ROOT / "maps"
    out.mkdir(exist_ok=True, parents=True)
    rows = {}
    for name in [*SPLITS, "train0", "train1", "train2"]:
        data = generate(name)
        path = out / (name + ".pt")
        if path.exists():
            assert torch.equal(torch.load(path, weights_only=True), data)
        else:
            torch.save(data, path)
        rows[name] = dict(
            count=len(data),
            layouts=data[:, 0].long().bincount(minlength=6).tolist(),
            hash=hashlib.sha256(data.numpy().tobytes()).hexdigest(),
        )
    (out / "manifest.json").write_text(json.dumps(rows, indent=2))
    print(rows)


def maps(name, device):
    a = torch.load(
        ROOT / "maps" / (name + ".pt"), weights_only=True, map_location="cpu"
    )
    info = json.loads((ROOT / "maps/manifest.json").read_text())[name]
    assert hashlib.sha256(a.numpy().tobytes()).hexdigest() == info["hash"]
    return a.to(device)


def predict(p, v, u, obs, bv, radius, horizon, margin):
    offset = torch.cat((p, obs), 1)[:, None] - p[:, :, None]
    ov = torch.cat((v, torch.zeros_like(obs[:, :-1]), bv[:, None]), 1)[:, None]
    delta = torch.zeros_like(p)
    minimum = None
    for h in range(1, horizon + 1):
        v = 0.75 * v
        delta = delta + 0.1 * v + 0.006 * u
        v = v + 0.1 * u
        gap = (
            (offset + (0.1 * h) * ov - delta[:, :, None]).norm(dim=-1) - radius
        ).amin(-1)
        minimum = gap if minimum is None else torch.minimum(minimum, gap)
    return (1 - minimum / margin).clamp(0, 1), minimum


class World:
    def __init__(self, bank, reward="R00", training=False):
        self.bank = bank
        self.horizon, self.margin = REWARDS[reward]
        self.training = training
        n = 128 if training else len(bank)
        self.n = n
        self.device = d = bank.device
        self.radius = bank.new_tensor([0.1] * 4 + [0.15] * 4 + [0.09])
        self.self_mask = torch.eye(4, 9, dtype=torch.bool, device=d)
        self.contact = (
            (self.radius + 0.1).expand(4, 9).masked_fill(self.self_mask, -torch.inf)
        )
        theta = torch.linspace(0, 2 * torch.pi, 33)[:32]
        self.beams = torch.stack((theta.cos(), theta.sin()), -1).to(d)
        self.initial = torch.arange(n, device=d)
        self.reset()

    def reset(self):
        self.idx = self.initial.clone()
        self.cursor = self.idx.new_tensor(self.n)
        self.tick = torch.zeros_like(self.idx)
        self.pos = self.bank[: self.n, 1:9].reshape(-1, 4, 2).clone()
        self.vel = torch.zeros_like(self.pos)
        self.last = torch.zeros_like(self.pos)
        self.bv = torch.zeros_like(self.pos[:, 0])
        self.arrived = torch.zeros_like(self.pos[..., 0], dtype=torch.bool)
        self.hit = torch.zeros_like(self.arrived)
        obs = self.obstacles(self.bank[: self.n], self.tick)
        self.scans = self.scan(self.pos, obs)[:, :, None].expand(-1, -1, 3, -1).clone()

    def state(self):
        return {
            k: getattr(self, k)
            for k in (
                "idx",
                "cursor",
                "tick",
                "pos",
                "vel",
                "last",
                "bv",
                "arrived",
                "hit",
                "scans",
            )
        }

    def load(self, data):
        for k, x in self.state().items():
            x.copy_(data[k])

    def obstacles(self, m, tick):
        y = 0.59 * torch.sin(m[:, 25] + tick * 0.1 * m[:, 26])
        blocker = torch.where((m[:, 0] == 3)[:, None], m[:, 27:29] * y[:, None], 9.0)
        return torch.cat((m[:, 17:25].reshape(-1, 4, 2), blocker[:, None]), 1)

    def scan(self, p, o):
        # Projection onto each ray, then intersection with the nearest disc.
        delta = torch.cat((p, o), 1)[:, None] - p[:, :, None]
        proj = delta @ self.beams.T
        side = (
            delta[..., 0, None] * self.beams[:, 1]
            - delta[..., 1, None] * self.beams[:, 0]
        )
        disc = self.radius[:, None].square() - side.square()
        dist = proj - disc.clamp_min(0).sqrt()
        mask = (disc > 0) & (proj > 0) & (~self.self_mask[..., None])
        return (1 - torch.where(mask, dist, 1.0).amin(-2)).clamp(0, 1)

    def observation(self):
        g = self.bank.index_select(0, self.idx)[:, 9:17].reshape(-1, 4, 2)
        return torch.cat((self.vel, g - self.pos, self.last, self.scans.flatten(2)), 2)

    def step(self, u):
        m = self.bank.index_select(0, self.idx)
        p = self.pos
        active = ~self.arrived
        cmd = u * active[..., None]
        obs = self.obstacles(m, self.tick)
        risk, pred = predict(
            p, self.vel, cmd, obs, self.bv, self.contact, self.horizon, self.margin
        )
        tick = self.tick + 1
        new_obs = self.obstacles(m, tick)
        bv = (new_obs[:, -1] - obs[:, -1]) / 0.1
        v = self.vel * 0.75
        for _ in range(5):
            dp = p[:, :, None] - torch.cat((p, new_obs), 1)[:, None]
            d = dp.norm(dim=-1)
            pen = torch.nn.functional.softplus((self.contact - d) / 0.001) * 0.001
            f = 500 * dp / d.clamp_min(1e-8)[..., None] * pen[..., None]
            force = torch.where(
                ((d >= 1.0e-6) & (d <= self.contact))[..., None], f, 0.0
            ).sum(2)
            v = v + (cmd + force) * 0.02
            p = (p + v * 0.02).clamp(-1.65, 1.65)
        p = torch.where(active[..., None], p, self.pos)
        gap = (torch.cat((p, new_obs), 1)[:, None] - p[:, :, None]).norm(dim=-1)
        peer = (
            (gap[:, :, :4] - 0.2).masked_fill(self.self_mask[:, :4], torch.inf).amin(2)
        )
        fixed = (gap[:, :, 4:8] - 0.1 - 0.15).amin(2)
        moving = gap[:, :, 8] - 0.1 - 0.09
        gaps = torch.stack((peer, fixed, moving), -1)
        nearest = gaps.amin(-1)
        collide = nearest <= 0.005
        goal = m[:, 9:17].reshape(-1, 4, 2)
        dist = (p - goal).norm(dim=-1)
        arrived = (dist < 0.1) | self.arrived
        hit = collide | self.hit
        progress = (self.pos - goal).norm(dim=-1) - dist
        near = (1 - nearest / 0.15).clamp(0, 1)
        reward = (
            active * (progress - 0.002)
            + (active & arrived).float()
            - 0.1 * collide
            - 1.5 * (collide & ~self.hit)
            - 0.015 * near
            - 0.02 * active * risk
        )
        v = v * (~arrived)[..., None]
        term = arrived.all(1)
        done = term | (tick >= 200)
        scan = self.scan(p, new_obs)
        scans = torch.cat((self.scans[:, :, 1:], scan[:, :, None]), 2)
        final = torch.cat((v, goal - p, u, scans.flatten(2)), 2)
        if self.training:
            offsets = done.long().cumsum(0)
            next_idx = torch.where(
                done,
                (self.cursor + offsets - 1).clamp_max(len(self.bank) - 1),
                self.idx,
            )
            self.cursor.add_(offsets[-1])
            self.idx.copy_(next_idx)
            start = self.bank.index_select(0, next_idx)
            init = start[:, 1:9].reshape(-1, 4, 2)
            self.pos.copy_(torch.where(done[:, None, None], init, p))
            self.tick.copy_(tick * (~done))
            # On reset all three scans must be identical.
            initial_scan = self.scan(
                init, self.obstacles(start, torch.zeros_like(tick))
            )
            self.scans.copy_(
                torch.where(done[:, None, None, None], initial_scan[:, :, None], scans)
            )
            self.last.copy_(u * (~done)[:, None, None])
            self.vel.copy_(v * (~done)[:, None, None])
            self.bv.copy_(bv * (~done)[:, None])
            self.arrived.copy_(arrived & ~done[:, None])
            self.hit.copy_(hit & ~done[:, None])
        else:
            self.tick.copy_(tick)
            self.pos.copy_(p)
            self.vel.copy_(v)
            self.bv.copy_(bv)
            self.scans.copy_(scans)
            self.last.copy_(u)
            self.arrived.copy_(arrived)
            self.hit.copy_(hit)
        return dict(
            final=final,
            reward=reward,
            done=done,
            term=term,
            gaps=gaps,
            hit=hit.any(1),
            layout=m[:, 0],
            risk=risk * active,
            pred=pred,
            near=near,
            active=active,
            progress=progress,
        )


if __name__ == "__main__":
    prepare()
