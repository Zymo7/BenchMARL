import torch

from examples.running.han_stability import count_safe_episodes, SETTINGS


def test_collision_across_collectors_and_reset():
    done = torch.tensor([[False, False], [False, True]])
    reset = torch.tensor([[True, False], [True, False]])
    info = {
        k: torch.zeros(2, 2, 2, dtype=torch.bool)
        for k in ("peer_contact", "obstacle_contact", "arrived")
    }
    info["peer_contact"][0, 0, 1] = True
    info["arrived"][:] = True
    safe, n, hits = count_safe_episodes(info, done, reset)
    assert (safe, n) == (1, 1)
    info["peer_contact"].zero_()
    info["obstacle_contact"][1, 1, 0] = True
    safe, n, hits = count_safe_episodes(
        info,
        torch.tensor([[True, True], [False, True]]),
        torch.tensor([[False, True], [True, False]]),
        hits,
    )
    assert (safe, n) == (1, 3)
    assert hits.tolist() == [False, True]


def test_screen_grid():
    assert {SETTINGS[f"T{i}"] for i in range(4)} == {
        (lr, length) for lr in (0.001, 0.0003) for length in (32, 64)
    }


def test_gate_jitter_is_opt_in_and_bounded():
    from examples.running.check_pair_navigation import make_pair

    env = make_pair("gate", 16)
    try:
        env.reset()
        scenario = env.scenario
        assert not scenario.gate_jitter
        assert scenario.goals[0].state.pos.unique(dim=0).shape[0] == 1
        scenario.gate_jitter = True
        env.reset()
        goals = scenario.goals[0].state.pos
        assert goals.unique(dim=0).shape[0] > 1
        assert (goals - goals.new_tensor([1.3, 0])).abs().max() <= 0.075
        assert scenario.world.agents[0].state.pos[:, 1].abs().max() <= 0.08
    finally:
        env.close()


def test_selection_uses_weaker_validation_layout_and_ignores_test(tmp_path):
    import json
    from examples.running.select_han_stability import select

    folder = tmp_path / "T2" / "0" / "gate"
    folder.mkdir(parents=True)
    for split, frame, x, y in [
        (6141, 1, 32, 21),
        (6141, 2, 25, 25),
        (45013, 3, 32, 32),
    ]:
        checkpoint = folder / f"checkpoint_{frame}.pt"
        checkpoint.touch()
        for layout, safe in (("gate", x), ("blocked", y)):
            (folder / f"eval_{split}_32_{layout}_{frame}.json").write_text(
                json.dumps(dict(summary=dict(safe=safe), checkpoint=str(checkpoint)))
            )
    assert select([tmp_path], "T2", 0)["frames"] == 2
