"""Episode metrics for the axis-aligned two-agent crossing tasks."""

import torch


def score_pair(positions, arrived, peer, obstacle, priority=None, window=16):
    """Inputs are post-step [time, agent, xy] and three [time, agent] flags.

    A conflict requires unfinished agents within 0.45 of each other and
    within 0.45 of the gate centre throughout the window. Neither may
    advance 0.05 net along its route. A yielding agent alone cannot trigger it.
    """
    x = positions[..., 0] * positions.new_tensor([1, -1])
    conflict = (
        (positions.norm(dim=-1) < 0.45).all(-1)
        & ((positions[:, 0] - positions[:, 1]).norm(dim=-1) < 0.45)
        & ~arrived.any(-1)
    )
    stalled = (
        conflict.unfold(0, window, 1).all(-1) if len(x) >= window else conflict[:0]
    )
    if len(stalled):
        stalled &= ((x[window - 1 :] - x[: len(stalled)]) < 0.05).all(-1)
    event = int(stalled.nonzero()[0].item()) + window if stalled.any() else None
    crossing = [int(t.nonzero()[0].item()) + 1 if t.any() else None for t in (x >= 0).T]
    order = sorted(
        [i for i in range(2) if crossing[i] is not None], key=crossing.__getitem__
    )
    complete = bool(arrived[-1].all())
    safe = complete and not bool(peer.any() or obstacle.any())
    waiting = ((positions.diff(dim=0).norm(dim=-1) < 0.005) & ~arrived[:-1]).sum(0)
    lead = torch.sign(x[:, 0] - x[:, 1])
    lead = lead[(x[:, 0] - x[:, 1]).abs() > 0.05]
    return dict(
        safe=safe,
        arrived=complete,
        timeout=not complete,
        peer_collision=bool(peer.any()),
        obstacle_collision=bool(obstacle.any()),
        deadlock=event is not None,
        deadlock_step=event,
        recovered=safe if event else None,
        recovery_steps=len(x) - event if event and safe else None,
        max_wait_steps=int(waiting.max()),
        steps=len(x),
        crossing_steps=crossing,
        role_reversals=int((lead[1:] != lead[:-1]).sum()),
        correct_order=None
        if priority is None
        else bool(order and crossing[0] != crossing[1] and order[0] == priority),
    )
