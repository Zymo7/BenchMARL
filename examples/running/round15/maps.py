"""Matched open, stationary and moving maps. The last disc alone can move."""

import hashlib
import json
import torch
from ..round14.world import ROOT as PREVIOUS, World

ROOT = PREVIOUS.parent / "15_静态训练与动态泛化"
NAMES = (
    "cross_open",
    "cross_fixed",
    "swarm_open",
    "swarm_fixed",
    "cross_moving",
    "swarm_moving",
)
GROUPS = ("R00", "Lag3", "Lag3D4")


def generate(name, *, seed=None):
    train = name.startswith("train")
    n = 16384 if train else (32 if name == "val" else 256)
    if seed is None:
        seed = 151001 + int(name[-1]) if train else dict(val=152107, test=152909)[name]
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(n, *shape, generator=gen)

    theta = rand() * 2 * torch.pi
    rot = torch.stack((theta.cos(), theta.sin(), -theta.sin(), theta.cos()), 1).view(
        n, 2, 2
    )
    angle = (rand(1) + rand(4).argsort(1) / 4) * 2 * torch.pi
    ring = torch.stack((angle.cos(), angle.sin()), -1)
    start = ring * (1.25 + 0.18 * rand(4, 1))
    goal = -ring * (1.25 + 0.18 * rand(4, 1))
    # Two ranks of two; same relative slot on the far side, with slight jitter.
    formation = torch.tensor(
        [[-0.21, -0.31], [-0.21, 0.31], [0.21, -0.31], [0.21, 0.31]]
    )
    slots = formation[rand(4).argsort(1)]
    offset = 1.12 + 0.08 * rand(1)
    a, b = [
        slots
        + (rand(4, 2) - 0.5) * 0.10
        + torch.stack((sign * offset, 0.22 * (rand(1) - 0.5)), -1)
        for sign in (-1, 1)
    ]
    center = torch.cat(
        (
            (0.46 + 0.10 * rand(1)) * (2 * (rand(1) > 0.5).float() - 1),
            0.7 * (rand(1) - 0.5),
        ),
        1,
    )
    phase = rand(1) * 2 * torch.pi
    speed = 0.45 + 0.30 * rand(1)
    rows = []
    for i in range(6 if name == "test" else 4):
        cross = i in (0, 1, 4)
        fixed = torch.full((n, 4, 2), 9.0)
        if i not in (0, 2):
            fixed[:, 0] = (center[:, None] @ rot).squeeze(1)
        rows.append(
            torch.cat(
                (
                    torch.full((n, 1), float(i)),
                    ((start if cross else a) @ rot).flatten(1),
                    ((goal if cross else b) @ rot).flatten(1),
                    fixed.flatten(1),
                    phase,
                    speed if i >= 4 else speed * 0,
                    rot[:, 1],
                ),
                1,
            )
        )
    data = torch.cat(rows)
    if train:
        data = data[torch.randperm(len(data), generator=gen)]
    assert data[:, 1:17].abs().max() < 1.65
    if name == "test":
        for j, k in [(1, 4), (3, 5)]:
            assert torch.equal(rows[j][:, 1:26], rows[k][:, 1:26])
            assert torch.equal(rows[j][:, 27:], rows[k][:, 27:])
    return data


def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def prepare():
    folder = ROOT / "maps"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {}
    for key in ("train0", "train1", "train2", "val", "test"):
        t = generate(key)
        meta[key] = dict(hash=digest(t), counts=t[:, 0].long().bincount().tolist())
        torch.save(t, folder / (key + ".pt"))
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(meta)


def maps(name, device):
    folder = ROOT / "maps"
    t = torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
    assert digest(t) == json.loads((folder / "manifest.json").read_text())[name]["hash"]
    if name != "test":
        assert (t[:, 0] < 4).all() and not t[:, 26].any()
    return t.to(device)


class StaticWorld(World):
    def obstacles(self, m, tick):
        y = 0.59 * torch.sin(m[:, 25])
        blocker = torch.where(
            ((m[:, 0] == 1) | (m[:, 0] == 3))[:, None], m[:, 27:29] * y[:, None], 9.0
        )
        return torch.cat((m[:, 17:25].reshape(-1, 4, 2), blocker[:, None]), 1)


if __name__ == "__main__":
    prepare()
