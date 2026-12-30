"""CUDA graph IPPO for the locked 128 x 32 round-14 protocol; no shared gradients."""

import argparse
import csv
import json
import time
from copy import deepcopy

import torch
from torch import nn
from tensordict.nn.distributions import NormalParamExtractor
from benchmarl.models.avoidance import Avoidance
from .world import ROOT, World, maps, POINTS, REWARDS, BRANCHES

EXTRACT = NormalParamExtractor(scale_mapping="biased_softplus_1.0")
EDGE = 1 - torch.finfo(torch.float32).resolution


def log_prob(mu, sigma, a):
    # SafeTanh endpoints represent tail probability, including saturated actions.
    x = a.clamp(-EDGE, EDGE).atanh()
    density = -0.5 * ((x - mu) / sigma).square() - sigma.log() - 0.9189385332046727
    jac = 2 * (0.6931471805599453 - x - nn.functional.softplus(-2 * x))
    sat = a.abs() >= EDGE
    z = (a.sign() * mu - a.new_full((), EDGE).atanh()) / sigma
    return torch.where(
        sat, torch.special.log_ndtr(torch.where(sat, z, 0.0)), density - jac
    ).sum(-1)


def critic():
    return nn.Sequential(
        nn.Linear(102, 256),
        nn.Tanh(),
        nn.Linear(256, 256),
        nn.Tanh(),
        nn.Linear(256, 1),
    )


def gae(reward, done, term, value, next_value):
    # Team termination cuts bootstrap. A time limit cuts the trace only.
    delta = reward + 0.99 * (~term[..., None]) * next_value - value
    carry = torch.zeros_like(delta[0])
    trace = []
    for t in reversed(range(len(delta))):
        carry = delta[t] + (0.99 * 0.9) * (~done[t, :, None]) * carry
        trace.append(carry)
    adv = torch.stack(trace[::-1])
    return adv, adv + value


def capture(function):
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = function()

    def play():
        graph.replay()
        return result

    return play


def write_line(path, d):
    exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(d))
        if not exists:
            w.writeheader()
        w.writerow(d)


def store(value, path):
    temp = path.with_suffix(".partial")
    torch.save(value, temp)
    temp.replace(path)


def copy_opt(opt, p, vals):
    for k, x in opt.state[p].items():
        if vals is None:
            x.zero_()
        else:
            x.copy_(vals[k])


class Job:
    actor_type = Avoidance
    world_type = World
    load_maps = staticmethod(maps)
    validation_layouts = ("static", "moving")

    def __init__(self, group, seed, reward, root=ROOT):
        self.group = group
        self.seed = seed
        self.reward = reward
        self.branch = "P3" if group in REWARDS else group
        self.directory = root / "runs" / f"{group}-{seed}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.start = 0 if self.branch == "P3" else 512
        self.src = root / "runs" / f"{reward}-{seed}" / "prefix.pt"
        torch.manual_seed(seed)
        self.actor = self.actor_type(self.branch).cuda()
        self.critic = critic().cuda()
        self.world = self.world_type(
            self.load_maps(f"train{seed}", "cuda"), reward, training=True
        )
        self.val = self.world_type(self.load_maps("val", "cuda"), reward)
        self.state = self.actor.initial(128)
        self.vstate = self.actor.initial(128)
        self.pa = [p for p in self.actor.parameters() if p.requires_grad]
        self.pc = list(self.critic.parameters())
        self.ao = torch.optim.Adam(
            self.pa, lr=0.0007, eps=1e-6, fused=True, capturable=True
        )
        self.co = torch.optim.Adam(
            self.pc, lr=0.0007, eps=1e-6, fused=True, capturable=True
        )
        self.initial_params = deepcopy(
            (self.actor.state_dict(), self.critic.state_dict())
        )
        self.initial_world = deepcopy(self.world.state())
        self.initial_val = deepcopy(self.val.state())
        self.columns = [
            "actor_loss",
            "critic_loss",
            "grad_actor",
            "grad_critic",
            "kl",
            "clip",
            "ratio_max",
        ]
        self.indices = torch.arange(16, device="cuda")
        self.to_sample = capture(self.sample)
        self.to_eval = capture(self.eval_step)
        self.data = {
            k: v.new_empty((32, *v.shape)) for k, v in self.to_sample().items()
        }
        self.first = {
            k: torch.empty_like(t) for k, t in self.state.items() if k != "history"
        }
        self.to_collect_init()
        self.to_value = capture(self.values)
        self.adv, self.target = self.to_value()
        self.update = capture(self.minibatch)
        self.initialize()

    @torch.no_grad()
    def initialize(self):
        self.actor.load_state_dict(self.initial_params[0])
        self.critic.load_state_dict(self.initial_params[1])
        self.world.load(self.initial_world)
        for v in self.state.values():
            v.zero_()
        saved = None
        if self.start:
            saved = torch.load(self.src, weights_only=True, map_location="cuda")
            assert (
                saved["batch"] == self.start
                and saved["reward"] == self.reward
                and saved["seed"] == self.seed
            )
            dif = self.actor.load_state_dict(saved["actor"], strict=False)
            assert not dif.unexpected_keys and all(
                n.startswith(("out.", "banks.", "ff.", "cell."))
                for n in dif.missing_keys
            )
            self.critic.load_state_dict(saved["critic"])
            self.world.load(saved["env"])
            self.state["history"].copy_(saved["history"])
        for k, p in self.actor.named_parameters():
            if p.requires_grad:
                copy_opt(self.ao, p, saved["ao"].get(k) if saved else None)
        for k, p in self.critic.named_parameters():
            copy_opt(self.co, p, saved["co"][k] if saved else None)
        torch.manual_seed(self.seed + 941510)
        if saved:
            torch.cuda.set_rng_state(saved["rng"].cpu())
            p3 = Avoidance().cuda()
            p3.load_state_dict(saved["actor"])
            obs = self.world.observation()
            reset = (self.world.tick == 0)[:, None, None]
            a, _ = self.actor.step(obs, self.state, reset)
            b, _ = p3.step(obs, self.state, reset)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.prefix = saved["actor"]

    def save_prefix(self):
        saved = dict(
            batch=512,
            reward=self.reward,
            seed=self.seed,
            actor=self.actor.state_dict(),
            critic=self.critic.state_dict(),
            history=self.state["history"],
            env=self.world.state(),
            ao={k: self.ao.state[p] for k, p in self.actor.named_parameters()},
            co={k: self.co.state[p] for k, p in self.critic.named_parameters()},
            rng=torch.cuda.get_rng_state(),
        )
        store(saved, self.src)

    @torch.no_grad()
    def sample(self):
        obs = self.world.observation()
        reset = (self.world.tick == 0)[:, None, None]
        hist = self.state["history"].clone()
        trace = {}
        out, post = self.actor.step(obs, self.state, reset, trace)
        for k, v in self.state.items():
            v.copy_(post[k])
        loc, std = EXTRACT(out)
        act = (loc + std * torch.randn_like(loc)).tanh().clamp(-EDGE, EDGE)
        lp = log_prob(loc, std, act)
        result = self.world.step(act)
        delta = trace.get("correction", torch.zeros_like(loc))
        return dict(
            obs=obs,
            reset=reset,
            hist=hist,
            action=act,
            lp=lp,
            correction=delta.norm(dim=-1).mean(),
            gate=trace["g"].mean(),
            eta=trace.get("etaE", torch.zeros_like(loc)).mean(),
            **result,
        )

    @torch.no_grad()
    def eval_step(self):
        obs = self.val.observation()
        out, post = self.actor.step(
            obs, self.vstate, (self.val.tick == 0)[:, None, None]
        )
        for k, v in self.vstate.items():
            v.copy_(post[k])
        result = self.val.step(out[..., :2].tanh())
        return result["term"], result["gaps"].amin(1) <= 0.005

    @torch.no_grad()
    def validate(self):
        self.val.load(self.initial_val)
        for v in self.vstate.values():
            v.zero_()
        term = torch.zeros(128, dtype=torch.bool, device="cuda")
        first = torch.zeros(128, 3, dtype=torch.bool, device="cuda")
        for _ in range(200):
            arrived, contact = self.to_eval()
            first |= contact & (~(term | first.any(1)))[:, None]
            term |= arrived
        hit = first.any(1)
        stats = torch.cat(
            ((term & ~hit)[:, None], hit[:, None], (~term & ~hit)[:, None], first), 1
        )
        counts = (
            stats.view(
                len(self.validation_layouts), 128 // len(self.validation_layouts), -1
            )
            .sum(1)
            .tolist()
        )
        return {
            f"{layout}_{k}": v
            for layout, row in zip(self.validation_layouts, counts)
            for k, v in zip(("safe", "hit", "timeout", "peer", "fixed", "dynamic"), row)
        }

    @torch.no_grad()
    def values(self):
        d = self.data
        value = self.critic(d["obs"]).squeeze(-1)
        nxt = self.critic(d["final"]).squeeze(-1)
        return gae(d["reward"], d["done"], d["term"], value, nxt)

    def minibatch(self):
        self.ao.zero_grad(set_to_none=True)
        self.co.zero_grad(set_to_none=True)
        idx = self.indices
        d = {
            k: self.data[k].index_select(1, idx)
            for k in ("obs", "hist", "reset", "action", "lp")
        }
        first = {k: x.index_select(0, idx) for k, x in self.first.items()}
        out = self.actor.sequence(d["obs"], d["hist"], d["reset"], first)
        lp = log_prob(*EXTRACT(out), d["action"])
        log_ratio = lp - d["lp"]
        ratio = log_ratio.exp()
        advantage = self.adv.index_select(1, idx)
        policy = -torch.minimum(
            ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
        ).mean()
        value = self.critic(d["obs"]).squeeze(-1)
        loss = (value - self.target.index_select(1, idx)).square().mean()
        (policy + loss).backward()
        ga = nn.utils.clip_grad_norm_(self.pa, 5.0, foreach=True)
        gc = nn.utils.clip_grad_norm_(self.pc, 5.0, foreach=True)
        self.ao.step()
        self.co.step()
        return torch.stack(
            (
                policy.detach(),
                loss.detach(),
                ga,
                gc,
                -log_ratio.detach().mean(),
                ((ratio.detach() - 1).abs() > 0.2).float().mean(),
                ratio.detach().max(),
            )
        )

    @torch.no_grad()
    def to_collect_init(self):
        for k, x in self.first.items():
            x.copy_(self.state[k])
        for t in range(32):
            data = self.to_sample()
            for k, x in self.data.items():
                x[t].copy_(data[k])

    def batch(self):
        self.to_collect_init()
        self.to_value()
        stats = []
        for _ in range(4):
            for idx in torch.randperm(128, device="cuda").view(8, 16).unbind():
                self.indices.copy_(idx)
                stats.append(self.update().clone())
        d = self.data
        ended = d["done"]
        safe = ended & d["term"] & ~d["hit"]
        counts = dict(
            episodes=ended.sum(),
            safe=safe.sum(),
            hit=(ended & d["hit"]).sum(),
            maps=self.world.cursor,
            **{f"layout{i}": (d["layout"] == i).sum() for i in range(4)},
        )
        means = {
            k: d[k].float().mean()
            for k in ("reward", "near", "risk", "correction", "gate", "eta")
        }
        means.update(
            risk_active=(d["risk"] > 0).float().mean(), pred_min=d["pred"].amin()
        )
        raw = torch.stack(stats)
        numbers = torch.cat(
            [
                raw.mean(0),
                raw[:, 2:4].amax(0),
                torch.stack(list(counts.values())),
                torch.stack(list(means.values())),
            ]
        )
        if not torch.isfinite(numbers).all():
            raise FloatingPointError(numbers)
        vals = numbers.tolist()
        keys = self.columns + ["peak_actor", "peak_critic"] + list(counts) + list(means)
        out = {k: int(v) if k in counts else v for k, v in zip(keys, vals)}
        assert (
            out["maps"] < len(self.world.bank)
            and sum(out[f"layout{i}"] for i in range(4)) == 4096
        )
        return out

    def run(self, smoke=False):
        start = time.monotonic()
        path = self.directory
        meta = dict(
            group=self.group,
            seed=self.seed,
            reward=self.reward,
            start=self.start,
            params=sum(p.numel() for p in self.actor.parameters()),
            trainable=sum(p.numel() for p in self.pa),
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            shapes=self.actor.shapes,
        )
        print("BEGIN", time.ctime(), meta, flush=True)
        (path / "settings.json").write_text(json.dumps(meta, indent=2))
        end = self.start + 5 if smoke else 733
        for b in range(self.start + 1, end + 1):
            stats = self.batch()
            write_line(
                path / "train.csv",
                dict(
                    batch=b, frames=b * 4096, seconds=time.monotonic() - start, **stats
                ),
            )
            if b in POINTS or b == end:
                v = self.validate()
                write_line(path / "val.csv", dict(batch=b, **v))
                print(
                    self.group,
                    self.seed,
                    b,
                    round(time.monotonic() - start, 1),
                    v,
                    flush=True,
                )
            if b == 512 or (smoke and self.start == 0 and b == end):
                self.save_prefix()
        assert all(p.isfinite().all() for p in list(self.actor.parameters()) + self.pc)
        if self.start and self.group != "Joint":
            assert all(
                torch.equal(v, self.actor.state_dict()[k])
                for k, v in self.prefix.items()
            )
        meta.update(seconds=time.monotonic() - start, batch=end, frames=end * 4096)
        (path / "settings.json").write_text(json.dumps(meta, indent=2))
        store(
            {k: v.cpu() for k, v in self.actor.state_dict().items()}, path / "actor.pt"
        )
        print("FINISH", self.group, self.seed, meta["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=[*REWARDS, *BRANCHES])
    p.add_argument("seed", type=int, choices=range(3))
    p.add_argument("--reward", choices=REWARDS, default="R00")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    root = ROOT / "smoke" if args.smoke else ROOT
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        job = Job(
            args.group,
            args.seed,
            args.group if args.group in REWARDS else args.reward,
            root,
        )
        job.run(args.smoke)
