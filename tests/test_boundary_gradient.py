import torch

from experiments.boundary_guided.map_loss import balanced_gradient_huber


def test_signed_gradient_pools_axes_and_balances_strata_and_bands():
    # Band 0 has a +5 dB jump in both columns, predicted in the wrong direction.
    # Its two horizontal non-jumps have errors +2. Ignore the masked column in band 1.
    target = torch.tensor([[[[0.0, 0.0], [5.0, 5.0]], [[2.0, float("nan")], [2.0, float("inf")]]]])
    pred = torch.tensor([[[[0.0, 2.0], [-5.0, -3.0]], [[2.0, 9.0], [3.0, 7.0]]]], requires_grad=True)
    mask = torch.isfinite(target)
    loss, by_stratum = balanced_gradient_huber(pred, target, mask)
    # Huber(delta=5) at -10 is 37.5, at +2 is 2, at +1 is 0.5.
    torch.testing.assert_close(loss, torch.tensor(((37.5 + 2.0) / 2 + 0.5) / 2))
    torch.testing.assert_close(by_stratum, torch.tensor([37.5, 1.25]))
    loss.backward()
    assert torch.isfinite(pred.grad).all() and not pred.grad[~mask].any()
    assert pred.grad[0, 0, 1, 0] < 0


def test_signed_gradient_counts_a_band_only_if_it_has_valid_pairs():
    target = torch.zeros(1, 2, 1, 2)
    pred = torch.tensor([[[[0.0, 2.0]], [[7.0, 5.0]]]], requires_grad=True)
    mask = torch.tensor([[[[True, True]], [[False, True]]]])
    loss, _ = balanced_gradient_huber(pred, target, mask)
    torch.testing.assert_close(loss, torch.tensor(2.0))
    empty, _ = balanced_gradient_huber(pred, target, torch.zeros_like(mask))
    torch.testing.assert_close(empty, torch.tensor(0.0))
    empty.backward()
    assert not pred.grad.any()
