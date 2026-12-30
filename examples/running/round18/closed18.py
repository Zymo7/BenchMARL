"""Closed-loop three-way test. No adaptation of thresholds on evaluation maps."""
import json
import time
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
import numpy as np
from benchmarl.models.navigation_memory import bounded_write
from ..round17.run import (layout,digest,environment,actor_for,Recorder,STEPS,ONSET,EVENTS,sector_change,positions,clearances,gate,brake,spans,thresholds)
from ..round16.train import load
from .verify import ROOT,audit
from .confirm18 import BANKS,NEW,CHECK,BANK

OUT=ROOT/"三结构闭环"
CAL=(180701,180702)
TEST=tuple(range(180801,180806))
ARMS=("E0","Scalar","Hebb")
SCENES=(6,7,4,5)

def file(block,arm="C0",mode="base"):
    return OUT/"runs"/("%d-%d-%d-%s-%s.npz"%(*block,arm,mode))

class Online:
    def __init__(self,seed,arm):
        self.base=load("E0",seed)
        self.m=load("E2",seed)
        self.arms=ARMS if arm=="C0" else (arm,)
        self.prev=self.prev2=None
        self.states={}

    def step(self,raw):
        raw=raw.half().float().flatten(0,1)
        dist=1-raw[:,20:52].unflatten(-1,(8,4)).amax(-1)
        if self.prev is None:
            self.prev=self.prev2=dist
        base=self.base(dict(raw=raw[None],dist=dist[None],prev=self.prev[None],prev2=self.prev2[None]))[0]
        self.prev2,self.prev=self.prev,dist
        risk=base[...,8]-25*(dist-.12)
        m=self.m
        out=[]
        for a in self.arms:
            if a=="E0":
                score=risk
            else:
                prior=self.states.get(a)
                forecast=dist if prior is None else prior[0]
                e=((dist-forecast)/.1).clamp(-2,2)
                q=raw[:,60:68]
                ctx=torch.stack((e.abs(),dist,q,raw[:,68:76],raw[:,52:60]),-1)
                k,rate=(m.gates(ctx)+m.bias).sigmoid().unbind(-1)
                inc=rate*(q>0)*e
                if a=="Scalar":
                    before=0 if prior is None else prior[1]
                    r=k*before*(1-inc.abs()/4)+inc
                    state=(r,)
                else:
                    assert a=="Hebb"
                    key=torch.nn.functional.normalize(m.key(raw[:,:16]).tanh(),dim=-1,eps=1e-4)
                    if prior is None:
                        w=raw.new_zeros(len(raw),16,8)
                    else:
                        w=bounded_write(prior[1]*k[:,None],torch.ones_like(k),(prior[2][:,:,None]*inc[:,None]).clamp(-1,1))
                    r=(w*key[:,:,None]).sum(1)
                    state=(w,key)
                self.states[a]=((dist+.1*(base[...,0]+m.gain[0]*r)).clamp(0,1),*state)
                score=risk+1.5*m.gain[8]*r
            out.append(score.amax(-1).reshape(-1,4))
        return torch.stack(out,-1)

@torch.inference_mode()
def simulate(job):
    torch.set_num_threads(1)
    block, arm, mode, cut = job
    bank, seed, scene = block
    path = file(block, arm, mode)
    if path.exists():
        with np.load(path) as old:
            assert old["threshold"] == cut
        return path.name, "reused"
    tic = time.monotonic()
    m = layout(bank, scene)
    actor, sha = actor_for("prefix", seed)
    fore = Online(seed, arm)
    n = len(m)
    s = environment(m)
    if scene >= 6:
        s.kind.fill_(EVENTS.index("reverse"))
        s.onset.fill_(ONSET)
    s.three_step_cost = 0.0
    rec = Recorder(s)
    travel = torch.zeros(n)
    hist = actor.initial(n)["history"]
    live = torch.ones(n, dtype=torch.bool)
    dur = torch.zeros(n, dtype=torch.long)
    clock = torch.zeros(n, 4, dtype=torch.long)
    pending = torch.zeros(n, 4, dtype=torch.bool)
    actions = torch.zeros(STEPS, n, 4, dtype=torch.int8)
    score = torch.zeros(STEPS, n, 4, len(fore.arms))
    near = torch.zeros(STEPS, n, 4, dtype=torch.bool)
    length = torch.zeros(n, 4, dtype=torch.long)
    for t in range(STEPS):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        reset = torch.full((n, 1, 1), t == 0, dtype=torch.bool)
        out, new, inputs = actor.encode(obs, hist, reset)
        x, active, _, _, risk = inputs
        u = out[..., :2].tanh()
        err, q = sector_change(
            obs[..., -64:-32],
            obs[..., -32:],
            hist[..., :2] - obs[..., 2:4],
            actor.directions,
        )
        ready = active & ~reset
        raw = torch.cat(
            (
                x,
                obs[..., :2],
                u,
                obs[..., -32:],
                new[..., 8:16],
                q * ready,
                ((err.abs() - 0.005) / 0.035).clamp(0, 1) * ready,
                risk,
            ),
            -1,
        )
        hist = new
        value = fore.step(raw)
        score[t] = value
        active = active.squeeze(-1) & live[:, None]
        length += active
        if arm == "C0":
            near[t] = (
                clearances(
                    positions(s.world.agents),
                    rec.fixed,
                    s.blocker.state.pos,
                    s.self_mask,
                ).amin(-1)
                <= 0.4
            )
        alert = value[..., 0] > cut
        if mode == "delay":
            alert, pending = pending, alert & active
        clock, start, engaged = gate(clock, alert, active)
        act = brake(u, obs[..., :2], engaged)
        actions[t] = start.byte() + 2 * engaged.byte() + 4 * (act != u).any(-1).byte()
        for i, a in enumerate(s.world.agents):
            a.action.u = act[:, i].clone()
            s.env_process_action(a)
        before = positions(s.world.agents)
        rec.advance(live, t + 1)
        travel += (positions(s.world.agents)-before).norm(dim=-1).mean(1)*live
        dur += live.long()
        live &= ~s.done()
        if not live.any():
            break
    r = rec.result(~live)
    assert torch.isfinite(score).all()
    assert torch.equal(r["first"], rec.who.any(1))
    assert torch.equal(r["outcome"] == 1, r["first_time"] > 0)
    data = dict(
        block=block,
        arm=arm,
        mode=mode,
        threshold=cut,
        actor=sha,
        maps=digest(m),
        duration=dur.numpy(),
        travel=travel.numpy(),
        length=length.numpy(),
        who=rec.who.numpy(),
        actions=actions.numpy(),
        **{
            k: r[k].numpy()
            for k in ["hits", "outcome", "first_time", "first_phase", "gap"]
        },
    )
    if arm == "C0":
        assert not actions.any()
        data.update(near=near.numpy(), scores=score.numpy())
    with path.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **data)
    path.with_suffix(".part").replace(path)
    return (
        path.name,
        round(time.monotonic() - tic, 2),
        r["outcome"].bincount(minlength=3).tolist(),
    )


def check():
    audit()
    assert ONSET==32 and STEPS==200
    seen=set()
    hashes={}
    for b in BANKS+NEW+CHECK+BANK+CAL+TEST:
        for sc in (4,5):
            m=layout(b,sc)
            ids={row.tobytes() for row in m.numpy()}
            if b in CAL+TEST:
                assert len(ids)==256 and not ids.intersection(seen)
                assert torch.equal(m,layout(b,sc+2))
                hashes[f"{b}-{sc}"]=digest(m)
            seen.update(ids)
    (OUT/"maps.json").write_text(json.dumps(hashes,indent=2))

def blocks(banks):
    return [(b,s,sc) for sc in SCENES for b in banks for s in range(3)]

def batch(jobs,n):
    with ProcessPoolExecutor(n) as pool:
        for f in as_completed([pool.submit(simulate,j) for j in jobs]):
            print(time.ctime(),f.result(),flush=True)

def baseline():
    torch.set_num_threads(1)
    check()
    jobs=[(b,"C0","base",float("inf")) for b in blocks(CAL)]
    print(simulate(jobs[0]),flush=True)
    batch(jobs[1:],23)

if __name__=="__main__":
    baseline()
