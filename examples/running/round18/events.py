import torch

TRAIN = (180001, 180002)
VAL = (180011,)
CAL = (180101, 180102)
TEST = tuple(range(180201, 180206))
BANKS = TRAIN + VAL + CAL + TEST
ONSET = 32
STEPS = 200


def post_reverse(scene):
    return (torch.arange(STEPS) >= ONSET) & (scene in (6, 7))


def masks(valid, duration, first):
    t = torch.arange(len(valid))[:, None]
    gap, echo = [], []
    for h in (1, 3, 5):
        gap.append(valid & (t + h <= duration))
        echo.append(valid & (t + h < duration) & ((first < 0) | (t + h < first)))
    return torch.stack(gap, -1), torch.stack(echo, -1)


def cases(ref, new):
    return tuple(
        int(x.sum())
        for x in (
            (ref == 1) & (new != 1),
            (ref == 1) & (new == 0),
            (ref != 1) & (new == 1),
        )
    )
