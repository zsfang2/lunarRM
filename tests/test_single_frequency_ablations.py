"""Single-frequency ablations must preserve sample identity and deployment shape."""
import pytest
import torch

from data.loader import LunarGeometryDataset
from data.sampling import ConsumedBatchSampler
from test_frequency_workflow import data_root
from training.config import resolve_config
from training.losses import frequency_training_loss, gap_neighbors


def test_pairs_share_transform_and_replay_tail(data_root):
    dataset = LunarGeometryDataset(data_root, augment=True, paired_augmentation=True)
    n = len(dataset.rows)
    for epoch in (0, 1, 2):
        dataset.set_epoch(epoch)
        low, high = dataset[0], dataset[n]
        assert (low["band"], high["band"]) == ("415", "58")
        assert low["augmentation_code"] == high["augmentation_code"]
        assert torch.equal(low["tx_map"], high["tx_map"])
        assert torch.equal(low["raw_dem_m"], high["raw_dem_m"])

    sampler = ConsumedBatchSampler(10, [7, 1, 5], 4, paired=True)
    batches = list(sampler)
    assert [len(batch) for batch in batches] == [4, 2]
    assert sorted(i for batch in batches for i in batch[::2]) == [1, 5, 7]
    for batch in batches:
        assert batch[1::2] == [i + 10 for i in batch[::2]]
    sampler.mark_consumed()
    restored = ConsumedBatchSampler(10, [7, 1, 5], 4, paired=True)
    restored.load_state_dict(sampler.state_dict())
    assert list(restored) == batches[1:]
    with pytest.raises(ValueError, match="sampler"):
        ConsumedBatchSampler(10, [7, 1, 5], 4).load_state_dict(sampler.state_dict())


def test_signed_jump_and_frequency_losses_exclude_invalid_labels():
    cfg = resolve_config(experiment="frequency_clearance", overrides={
        "paired_sampling": True, "edge_loss_weight": .05, "delta_loss_weight": .1})
    target = torch.tensor([[[[0., 10., float("nan")]]], [[[30., 10., 9.]]]])
    pred = torch.tensor([[[[0., 4., 12.]]], [[[34., 11., 8.]]]], requires_grad=True)
    batch = {"band": ["415", "58"], "sample_id": ["same", "same"],
             "augmentation_code": torch.tensor([3, 3]), "valid_mask": target.isfinite(),
             "training_target_db": target}
    details = frequency_training_loss(pred, batch, cfg)
    map_mse = (36 / 2 + 18 / 3) / 2
    edge = (36 + 9) / 2
    delta = (16 + 49) / 2
    assert details["loss"].item() == pytest.approx(map_mse + .05*edge + .1*delta)
    details["loss"].backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[0, 0, 0, 2] == 0
    batch["sample_id"][1] = "different"
    with pytest.raises(ValueError, match="aligned"):
        frequency_training_loss(pred, batch, cfg)


def test_gap_weight_and_empty_auxiliary_populations():
    cfg = resolve_config(experiment="frequency_clearance", overrides={
        "paired_sampling": True, "gap_neighbor_weight": 2, "edge_loss_weight": 1, "delta_loss_weight": 1})
    target = torch.zeros(2, 1, 1, 6)
    mask = torch.tensor([[[[False, True, True, True, False, False]]],
                         [[[True, False, False, False, True, True]]]])
    pred = torch.ones_like(target, requires_grad=True)
    batch = {"band": ["415", "58"], "sample_id": ["a", "a"], "augmentation_code": torch.tensor([0, 0]),
             "valid_mask": mask, "training_target_db": target.masked_fill(~mask, float("nan"))}
    details = frequency_training_loss(pred, batch, cfg)
    assert details["loss"].item() == 1
    assert all(details["components"][k].item() == 0 for k in ("edge_db2", "delta_db2"))
    assert not gap_neighbors(torch.ones_like(mask)).any()
    mask[:] = True
    mask[0, 0, 0, 0] = False
    batch["training_target_db"] = target
    pred = torch.zeros_like(target)
    pred[0, 0, 0, 1] = 1
    assert gap_neighbors(mask).sum().item() == 2
    from dataclasses import replace
    loss = frequency_training_loss(pred, batch, replace(cfg, delta_loss_weight=0))["loss"]
    assert loss.item() == pytest.approx(.5 * 2 / 7)


def test_refinement_preserves_initial_single_frequency_prediction():
    from dataclasses import replace
    from models.network import build_model

    cfg = resolve_config(experiment="frequency_clearance", overrides={"width": 64})
    original = build_model(cfg).eval()
    refined = build_model(replace(cfg, decoder_refinement=True)).eval()
    assert sum(p.numel() for p in refined.decoder_refinement.parameters()) == 2192
    features = torch.randn(1, len(cfg.features), 32, 32)
    fspl = torch.full((1, 1, 32, 32), 100.)
    for hz in (415e6, 5775e6):
        f = torch.tensor([hz])
        with torch.no_grad():
            expected = original(features, fspl, f)
        actual = refined(features, fspl, f)
        assert actual.shape == fspl.shape and torch.equal(actual, expected)
    actual.sum().backward()
    assert refined.decoder_refinement.layers[-1].weight.grad.abs().sum() > 0
    assert "decoder_refinement" not in original.get_extra_state()
    assert refined.get_extra_state()["decoder_refinement"] is True
