import math

import numpy as np
import torch

from experiments.deep_attenuation.model import (DB_TO_LOG, FREQUENCIES, AttenuationMap, DeepLocator,
                                               combine_power, face_average, make_requests)
from experiments.deep_attenuation.scenes import partition
from experiments.deep_attenuation.train import bin_scores, condition


PHYSICAL = dict(spacing_m=1., tx_agl_m=3., rx_agl_m=1., min_distance_m=.001)


def test_frequency_request_and_face_geometry():
    h = 32
    dem = torch.zeros(1, h, h)
    tx = torch.tensor([[8, 11]])
    paths = torch.ones(1, 2, h, h)
    paths[:, 0, 8:, 16:] = -1.
    req = make_requests(dem, tx, paths, torch.tensor([FREQUENCIES]), PHYSICAL)
    low = make_requests(dem, tx, paths, torch.tensor([[FREQUENCIES[0]]]), PHYSICAL)
    for paired, single in zip(req, low):
        torch.testing.assert_close(paired[:1], single)
    torch.testing.assert_close(req.relative_gain[0], req.relative_gain[1])
    assert (req.relative_gain[:, :, 20, 20] == 0).all()
    assert (req.reference_pl[:, :, 20, 20] == req.fspl[:, :, 20, 20]).all()
    torch.testing.assert_close(req.fspl[1] - req.fspl[0], torch.full_like(req.fspl[0],
                               20*math.log10(FREQUENCIES[1]/FREQUENCIES[0])), atol=2e-5, rtol=0)
    vis = (paths[:, :1] >= 0).float()
    torch.testing.assert_close(face_average(vis).rot90(1, (-2, -1)), face_average(vis.rot90(1, (-2, -1))))


def test_power_control_and_its_gradients():
    rho = torch.tensor([1., 0.])
    base = torch.tensor([85., 85.])
    bg = torch.tensor([30., 30.], requires_grad=True)
    att = torch.tensor([35., 35.], requires_grad=True)
    hard = combine_power(base, rho, bg, att, False)
    soft = combine_power(base, rho, bg, att, True)
    assert hard[0] <= base[0] and soft[0] > base[0] + 34
    torch.testing.assert_close(hard[1], soft[1])
    torch.testing.assert_close(soft, base + att - torch.log(rho + (-DB_TO_LOG*bg).exp())/DB_TO_LOG)
    soft.sum().backward()
    assert torch.isfinite(bg.grad).all() and (att.grad > 0).all()


def test_oof_routing_and_frequency_masks():
    class Constant(torch.nn.Module):
        def __init__(self, val):
            super().__init__()
            self.val = val
        def forward(self, x):
            return torch.full_like(x[:, :1], self.val)
    models = {k: Constant(v) for k, v in (("fold0", -2), ("fold1", 2), ("full", 0))}
    features = torch.zeros(4, 2, 3, 3)
    fold = torch.tensor([1, 0])
    p = condition(models, features, fold, True)
    assert (p[:2] > .5).all() and (p[2:] < .5).all()
    assert (condition(models, features, fold, False) == .5).all()
    rows = [dict(terrain_id=str(i), group="single") for i in range(30)] * 2
    assignments = partition(rows, 42)
    assert len(assignments) == 30 and list(assignments.values()).count(-1) == 3
    hist = np.zeros((2, 2, 65536), dtype=np.int64)
    l = torch.tensor([-1., 1., 1.])
    bin_scores(hist, 0, l, torch.tensor([True, False, True]), torch.tensor([True, True, False]))
    assert hist[0, 0].sum() == 2 and hist[0, 1].sum() == 1 and hist[1].sum() == 0


def test_both_models_update_on_a_single_request():
    torch.set_num_threads(1)
    dem = torch.zeros(1, 32, 32)
    req = make_requests(dem, torch.tensor([[2, 3]]), torch.ones(1, 2, 32, 32),
                        torch.tensor([[FREQUENCIES[1]]]), PHYSICAL)
    loc, decoder = DeepLocator(), AttenuationMap()
    p = loc(req.features).sigmoid()
    pred = decoder(req, p.detach())
    assert pred.shape == p.shape == (1, 1, 32, 32)
    p.mean().backward()
    pred.mean().backward()
    for model in (loc, decoder):
        assert torch.count_nonzero(model.head.weight.grad)
        assert torch.isfinite(model.head.weight.grad).all()
