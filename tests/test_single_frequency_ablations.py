"""Single-frequency ablations must preserve sample identity and deployment shape."""
import pytest
import torch

from data.loader import LunarGeometryDataset
from data.sampling import ConsumedBatchSampler
from test_frequency_workflow import data_root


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
