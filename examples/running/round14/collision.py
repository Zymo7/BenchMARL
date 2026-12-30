"""Sample physical states during native VMAS evaluation with selectable blocker timing.

Stage 0 is after pre_step (before integration), stages 1..5
are the completed integrations, and 6 includes the post_step parking reset.
An episode remains live through the integration of its final control step.
"""

import torch


def positions(entities):
    return torch.stack([a.state.pos for a in entities], 1)


def clearances(p, obstacles, blocker, self_mask):
    """Round 14 geometry. Preserve the original float32 order of operations."""
    peer = (torch.cdist(p, p) - 0.2).masked_fill(self_mask, torch.inf).amin(-1)
    fixed = (torch.cdist(p, obstacles) - 0.1 - 0.15).amin(-1)
    moving = (p - blocker[..., None, :]).norm(dim=-1) - 0.1 - 0.09
    return torch.stack((peer, fixed, moving), -1)


class CollisionRecorder:
    """Observer for four-agent evaluations with synchronous physics substeps."""

    def __init__(self, scenario, continuous=False):
        self.continuous = continuous
        self.s = scenario
        w = scenario.world
        self.agents = w.agents
        assert len(self.agents) == 4 and w._substeps == 5
        assert scenario.contact_tolerance == 0.005
        assert all(a.shape.radius == 0.1 for a in self.agents)
        assert all(o.shape.radius == 0.15 for o in scenario.obstacles)
        assert scenario.blocker.shape.radius == 0.09
        self.fixed = positions(scenario.obstacles)
        self.minima = self.fixed.new_full((len(self.fixed), 3), torch.inf)
        self.phase = torch.full_like(scenario.tick, -1, dtype=torch.long)
        self.max_force = torch.zeros_like(self.minima[:, 0])
        self.force_step = torch.full_like(self.phase, -1)
        self.when = torch.full_like(self.phase, -1)
        self.first = torch.zeros_like(self.minima, dtype=torch.bool)
        self.first_agents = torch.zeros_like(scenario.goal_reached)
        self.first_parked = torch.zeros_like(self.phase, dtype=torch.bool)
        self.end_min = torch.full_like(self.max_force, torch.inf)
        self.end_first = torch.zeros_like(self.first)
        self.end_hits = torch.zeros_like(self.first)
        self.end_when = torch.full_like(self.phase, -1)
        self.control_min = torch.full_like(self.max_force, torch.inf)
        self._states = []
        self._forces = []

    def advance(self, live, step):
        """Read all agent positions together after each VMAS integration."""
        s = self.s
        w = s.world
        end_entity = w.entities[-1]
        original = w._integrate_state
        was_local = "_integrate_state" in vars(w)
        self._states.clear()
        self._forces.clear()
        parked = s.goal_reached.clone()

        # The native solver computes contact forces at the start of each
        # integration. Advance the prescribed path alongside the agents,
        # only after all entities have completed the same integration.
        start = s.blocker.state.pos.clone()
        s.pre_step()
        end = s.blocker.state.pos.clone()
        if self.continuous:
            path = (
                [start]
                + [
                    s.blocker_position(s.tick - 1 + k / w._substeps)
                    for k in range(1, w._substeps)
                ]
                + [end]
            )
            s.blocker.set_pos(start, None)

        def observed(entity, substep):
            original(entity, substep)
            if entity is end_entity:
                assert len(self._states) == substep + 1
                if self.continuous:
                    s.blocker.set_pos(path[substep + 1], None)
                self._states.append(positions(self.agents))
                self._forces.append(
                    torch.stack([w.forces_dict[a] for a in self.agents], 1)
                )

        self._states.append(positions(self.agents))
        w._integrate_state = observed
        try:
            w.step()
        finally:
            if was_local:
                w._integrate_state = original
            else:
                del w._integrate_state
        assert len(self._states) == 6
        s.post_step()
        self._states.append(positions(self.agents))
        # There is no gravity, friction force or actuator perturbation in
        # this benchmark. Drag is applied separately in the first substep.
        command = torch.stack([a.action.u for a in self.agents], 1)
        force = (torch.stack(self._forces) - command).norm(dim=-1).amax((0, 2))
        gaps = clearances(
            torch.stack(self._states),
            self.fixed,
            torch.stack([*path, end]) if self.continuous else end,
            s.self_mask,
        )
        return self.observe(gaps, force, live, parked, step)

    def observe(self, gaps, force, live, parked, step):
        """gaps has shape [phase, episode, agent, object class]."""
        threshold = self.s.contact_tolerance
        end_gap = gaps[-1].amin(1)
        end_contact = (end_gap <= threshold) & live[:, None]
        end_fresh = end_contact.any(1) & (self.end_when < 0)
        self.end_first[end_fresh] = end_contact[end_fresh]
        self.end_when[end_fresh] = step
        self.end_hits |= end_contact
        self.end_min = torch.where(
            live, torch.minimum(self.end_min, end_gap.amin(1)), self.end_min
        )
        self.max_force = torch.where(
            live, torch.maximum(self.max_force, force), self.max_force
        )
        self.force_step[(force > 0) & live & (self.force_step < 0)] = step
        # Pre-integration and endpoint only, for quantifying how much each
        # extra sampling point adds over the archived endpoint criterion.
        ends = torch.minimum(gaps[0], gaps[-1]).amin((1, 2))
        self.control_min = torch.where(
            live, torch.minimum(self.control_min, ends), self.control_min
        )
        per_phase = gaps.amin(2)
        self.minima = torch.where(
            live[:, None], torch.minimum(self.minima, per_phase.amin(0)), self.minima
        )
        any_event = per_phase.amin(-1) <= threshold
        fresh = live & (self.when < 0) & any_event.any(0)
        if fresh.any():
            rows = fresh.nonzero().flatten()
            phase = any_event[:, rows].long().argmax(0)
            self.phase[rows] = phase
            self.when[rows] = step
            contact = gaps[phase, rows] <= threshold
            self.first[rows] = contact.any(1)
            self.first_agents[rows] = contact.any(2)
            self.first_parked[rows] = (contact.any(2) & parked[rows]).any(1)
        return gaps.amin((0, 3)), self.first_agents & fresh[:, None]

    def result(self, reached):
        hit = self.minima <= self.s.contact_tolerance
        assert not (self.end_hits & ~hit).any()
        assert torch.equal(self.when > 0, hit.any(1))
        assert torch.equal(self.first.any(1), hit.any(1))
        assert (
            torch.isfinite(self.minima).all() and torch.isfinite(self.max_force).all()
        )
        assert (self.minima.amin(1) <= self.control_min).all() and (
            self.control_min <= self.end_min
        ).all()
        return dict(
            gap=self.minima.amin(1),
            gap_type=self.minima,
            first_time=self.when,
            first=self.first,
            hits=hit,
            first_phase=self.phase,
            first_agents=self.first_agents,
            first_parked=self.first_parked,
            peak_force=self.max_force,
            force_step=self.force_step,
            control_gap=self.control_min,
            endpoint_gap=self.end_min,
            endpoint_first=self.end_first,
            endpoint_hits=self.end_hits,
            endpoint_first_time=self.end_when,
            endpoint_outcome=outcome(self.end_hits, reached),
            outcome=outcome(hit, reached),
        )


def outcome(hits, reached):
    return torch.where(hits.any(1), 1, torch.where(reached, 0, 2))
