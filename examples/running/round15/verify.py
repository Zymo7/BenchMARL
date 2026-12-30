"""Check trained checkpoints and verify off-mode equivalence on test inputs."""

import torch
from .maps import GROUPS, maps
from .evaluate import environment, actor_for
from .summary import training


@torch.inference_mode()
def check():
    training()
    s = environment(maps("test", "cpu"))
    obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
    for i in range(3):
        a = actor_for("prefix", i)[0]
        for g in GROUPS[1:]:
            b = actor_for(g, i)[0]
            if g == "Lag3D4":
                print(g, i, "D norm", b.banks["E"].D.norm().item())
                assert b.banks["E"].D.norm() > 0
            u = a.initial(128)
            v = b.initial(128)
            for t, x in enumerate(obs.split(128)):
                init = torch.full((128, 1, 1), t == 0)
                ctl = {"off": torch.ones_like(init)}
                if g == "Lag3":
                    ctl.update(
                        {
                            k: torch.zeros_like(init)
                            for k in ("clear", "freeze", "shuffle")
                        }
                    )
                z, u = a.step(x, u, init)
                y, v = b.step(x, v, init, intervention=ctl)
                assert torch.equal(y, z)
            print(g, i, "off matches prefix")


if __name__ == "__main__":
    check()
