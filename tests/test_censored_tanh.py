import torch
from torchrl.modules import TanhNormal

from benchmarl.algorithms.ippo import CensoredTanhNormal


def test_endpoint_mass_and_interior():
    edge = torch.tensor(1 - torch.finfo(torch.float32).resolution)
    loc = torch.tensor([[edge.atanh(), 0.2], [-edge.atanh(), 0.2]], requires_grad=True)
    scale = torch.ones_like(loc)
    value = torch.tensor([[edge, 0.1], [-edge, 0.1]])
    actual = CensoredTanhNormal(loc, scale).log_prob(value)
    interior = TanhNormal(loc[:, 1:], scale[:, 1:]).log_prob(value[:, 1:])
    torch.testing.assert_close(actual, interior + torch.tensor(0.5).log())
    actual.sum().backward()
    assert torch.isfinite(loc.grad).all()
    assert loc.grad[0, 0] > 0 > loc.grad[1, 0]
    x = value / 2
    torch.testing.assert_close(
        CensoredTanhNormal(loc, scale).log_prob(x), TanhNormal(loc, scale).log_prob(x)
    )


def test_saturated_ppo_ratio_on_replay():
    # First component saturated in the failing G1 minibatch.
    loc = torch.tensor([[10.079443, 0.113918]], requires_grad=True)
    scale = torch.tensor([[0.022545, 0.251344]], requires_grad=True)
    action = torch.tensor([[0.9999989867210388, 0.091842]])
    old = loc.detach() + torch.tensor([[0.05, 0.0]])

    def ratio(cls):
        return (
            cls(loc, scale).log_prob(action) - cls(old, scale.detach()).log_prob(action)
        ).exp()

    assert torch.isinf(ratio(TanhNormal)).all()
    weight = ratio(CensoredTanhNormal)
    torch.testing.assert_close(weight, torch.ones_like(weight))
    weight.sum().backward()
    for tensor in (loc, scale):
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad[0, 0] == 0
