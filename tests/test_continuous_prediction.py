"""第九阶段合成数据核查，不依赖真实数据、GPU或网络。"""

import numpy as np
import pytest
import torch
from src.trajectory_analysis import statistics, annual_blocks
from src.rollout import rollout_normalized


def test_metrics_against_hand_calculation():
    r = statistics(np.array([[-2.0, 0.0], [2.0, 4.0]]))
    assert r["rmse_k"] == pytest.approx(6**0.5)
    assert r["mae_k"] == 2 and r["bias_k"] == 1 and r["max_absolute_k"] == 4
    assert r["p95_absolute_k"] == pytest.approx(3.7)
    assert r["p99_absolute_k"] == pytest.approx(3.94)


def test_chunking_keeps_autonomous_state_and_weather_alignment():
    class Model(torch.nn.Module):
        def forward(self, x):
            return 0.5 * x[:, :1] + 0.25 * x[:, 1:2] + 0.125 * x[:, 4:5]

    model = Model()
    initial = torch.ones(1, 1, 5)
    weather = torch.arange(27, dtype=torch.float32).reshape(1, 9, 3)
    z = torch.linspace(0, 1, 5)
    full = rollout_normalized(model, initial, weather, z, warmup_steps=1)
    first = rollout_normalized(model, initial, weather[:, :4], z, warmup_steps=1)
    last = rollout_normalized(
        model,
        torch.tensor(
            first.temperature_normalized[
                :,
                -1:,
            ]
        ),
        weather[:, 3:],
        z,
        warmup_steps=1,
    )
    joined = np.concatenate((first.temperature_normalized, last.temperature_normalized[:, 1:]), axis=1)
    np.testing.assert_array_equal(joined, full.temperature_normalized)
    state = 1.0
    for j in range(8):
        state = 0.5 * state + 0.25 * (3 * j) + 0.125 * (3 * (j + 1))
        assert joined[0, j + 1, 0] == state


def test_year_blocks_do_not_duplicate_boundary_samples():
    t = np.arange(1, 175201)
    blocks = [t[i:j] for i, j in annual_blocks(len(t))]
    assert len(blocks) == 20
    assert all(len(x) == 8760 for x in blocks)
    np.testing.assert_array_equal(np.concatenate(blocks), t)
    assert blocks[0][0] == 1 and blocks[-1][-1] == 175200
