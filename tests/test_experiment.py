"""合成逐时数据验证公开配置、内存映射、训练和连续递推。不访问真实数据。"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src import experiment
from src.continuous_prediction import continuous_prediction
from src.dataset import WEATHER_NAMES, file_sha256
from src.experiment_data import make_bundle, open_field
from src.fno_official import FNOConfig, OfficialFNO1d
from src.process import layer_labels

PLAN = Path("experiments/training/pino_two_year.yaml")


def synthetic(tmp_path):
    t = np.arange(61)
    z = np.linspace(0, 3.74, 512)
    weather = {k: (i + 1) * np.maximum(1, t).astype(float) for i, k in enumerate(WEATHER_NAMES)}
    np.save(tmp_path / "reference_deg_c.npy", 13 + np.sin(t[:, None] + z))
    np.savez(
        tmp_path / "coordinates_weather.npz",
        time_h=t,
        depth_m=z,
        weather_time_index=np.maximum(t, 1),
        **weather,
        **layer_labels(z),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "effective_time_h": [0, 60],
                "steps": 60,
                "nonfinite_count": 0,
                "processed_directory": str(tmp_path),
                "normalization_refit": False,
                "spatial_grid_equal_to_training_source": True,
                "units": {"temperature": "degC", "depth": "m", "time": "h"},
                "weather": {k: {"unit": u} for k, u in zip(WEATHER_NAMES, ("degC", "m/s", "W/m^2"))},
                "array_sha256": {p.name: file_sha256(p) for p in tmp_path.glob("*.np*")},
            }
        ),
        encoding="utf8",
    )
    spec = experiment.load_plan(PLAN)
    spec["field"].update(path=str(manifest), sha256=file_sha256(manifest), time_nodes=61)
    spec.update(
        train_hours=6,
        validation_hours=4,
        rollout_steps=3,
        device="cpu",
        stage1_epochs=1,
        stage2_epochs=1,
        batch_size=3,
    )
    return spec, open_field(spec["field"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("typo", 1),
        ("lambda_pde", float("nan")),
        ("lambda_asphalt", True),
        ("lambda_rollout", -1),
        ("rollout_steps", 9000),
        ("early_stopping_patience", 0),
        ("stage2_learning_rate", "guess"),
        ("train_hours", 174000),
        ("output_root", "data/raw"),
    ],
)
def test_invalid_plan(tmp_path, key, value):
    config = tmp_path / "invalid.yaml"
    config.write_text(yaml.safe_dump({**yaml.safe_load(PLAN.read_text(encoding="utf8")), key: value}))
    with pytest.raises(ValueError):
        experiment.load_plan(config)


def test_duplicate_keys_and_prediction_bounds(tmp_path):
    config = tmp_path / "duplicate.yaml"
    config.write_text(PLAN.read_text(encoding="utf8") + "\nseed: 9\n")
    with pytest.raises(ValueError, match="重复"):
        experiment.load_plan(config)
    prediction = Path("experiments/prediction/rollout_20y.yaml")
    assert experiment.load_plan(prediction, prediction=True)["steps"] == 175200
    config.write_text(prediction.read_text(encoding="utf8").replace("start_h: 0", "start_h: 1"))
    with pytest.raises(ValueError, match="越界"):
        experiment.load_plan(config, prediction=True)


def test_config_propagation(tmp_path):
    path = tmp_path / "run.yaml"
    changed = dict(
        lambda_pde=0.3,
        lambda_asphalt=0.4,
        lambda_rollout=0.5,
        rollout_steps=8,
        early_stopping_patience=7,
        stage2_learning_rate=0.0002,
    )
    path.write_text(yaml.safe_dump({**yaml.safe_load(PLAN.read_text(encoding="utf8")), **changed}))
    spec = experiment.load_plan(path)
    cfg = experiment.effective_config(spec, tmp_path, tmp_path, 0.0001)
    for key in changed.keys() - {"stage2_learning_rate"}:
        assert getattr(cfg, key) == changed[key]
    assert cfg.learning_rate == 0.0002
    assert (
        experiment.effective_config(experiment.load_plan(PLAN), tmp_path, tmp_path, 0.0001).learning_rate
        == 0.0001
    )


@pytest.mark.parametrize("hours", [4, 6, 12])
def test_readonly_and_split(tmp_path, hours):
    spec, field = synthetic(tmp_path)
    spec["train_hours"] = hours
    bundle = make_bundle(field, spec)
    assert bundle.normalizer.fit_time_indices == tuple(range(hours + 1))
    assert bundle.datasets["val"][0]["current_time_h"] == hours
    assert bundle.datasets["test"][0]["target_time_h"] == hours + 5
    with pytest.raises(ValueError):
        field.arrays["temperature"][0, 0] = 0
    with pytest.raises(ValueError, match="划分"):
        make_bundle(field, {**spec, "train_hours": hours + 1}, bundle.normalizer)
    with (tmp_path / "coordinates_weather.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="哈希"):
        open_field(spec["field"])


def test_chunked_public_entry(tmp_path):
    class Advance(torch.nn.Module):
        def forward(self, x):
            return x[:, :1] + 1

    spec, field = synthetic(tmp_path)
    norm = make_bundle(field, spec).normalizer
    out = tmp_path / "pred"
    out.mkdir()
    a = field.arrays
    initial = np.full(512, norm.statistics["temperature"].mean)
    result = continuous_prediction(
        Advance(),
        norm,
        initial,
        {k: a[k][7:] for k in WEATHER_NAMES},
        a["depth"],
        a["time"][7:],
        out,
        chunk_steps=24,
        device="cpu",
    )
    assert result["successful"] and result["start_h"] == 7
    # 初值标准化后恰为零，每小时加一，在 float32 精确整数范围内。
    np.testing.assert_array_equal(np.load(out / "prediction_normalized.npy")[:, 0], np.arange(54))


def test_synthetic_training_chain(tmp_path, monkeypatch):
    spec, field = synthetic(tmp_path)
    bundle = make_bundle(field, spec)

    def directory(root, mode):
        path = tmp_path / root.name / mode
        if path.exists():
            path = path.with_name("resumed")
        path.mkdir(parents=True)
        return path

    monkeypatch.setattr(experiment, "create_run_directory", directory)
    experiment.configure_randomness(spec["seed"])

    def model():
        return OfficialFNO1d(FNOConfig(residual=False))

    first = experiment.train_stage(spec, bundle, model(), PLAN, None, None, False)
    resumed = experiment.train_stage(spec, bundle, model(), PLAN, None, first / "last.pt", False)
    history = torch.load(resumed / "last.pt", map_location="cpu", weights_only=True)
    assert history["epoch"] == 1
    assert (
        history["history"]
        == torch.load(first / "last.pt", map_location="cpu", weights_only=True)["history"]
    )
    second = experiment.train_stage(spec, bundle, model(), PLAN, first, None, False)
    saved = torch.load(second / "last.pt", map_location="cpu", weights_only=True)
    assert saved["epoch"] == 1
    assert "val_step_03_global_rmse_k" in saved["history"][0]
    assert "val_step_04_global_rmse_k" not in saved["history"][0]
    assert saved["signature"]["splits"]["test"] == [11, 60, 50]
    from src.continuous_prediction import load_frozen

    frozen, norm, device = load_frozen({**spec, "model_run": str(second)})
    assert device == "cpu" and norm == bundle.normalizer
    # make_checkpoint 将官方非张量 _metadata 放在模型配置签名中，分别核验两部分。
    state = frozen.state_dict()
    assert set(state) == set(saved["model"]) | {"_metadata"}
    assert (
        experiment.road_signature(
            experiment.effective_config(spec, second, first, 0.001), bundle, frozen
        )["model"]
        == saved["signature"]["model"]
    )
    for key, value in saved["model"].items():
        assert torch.equal(value, state[key])
    from src import continuous_prediction as prediction

    monkeypatch.setattr(prediction, "create_run_directory", directory)
    out = prediction.evaluate_frozen(spec, bundle, frozen, second)
    metrics = json.loads((out / "single_step.json").read_text(encoding="utf8"))["frozen_model"]
    assert metrics["test"]["targets_h"] == [11, 60]
    for name, start in (("full", 0), ("heldout", 10)):
        result = json.loads((out / name / "execution.json").read_text(encoding="utf8"))
        assert result["start_h"] == start and result["completed_steps"] == 60 - start


def test_analysis_time_origin_and_hand_error(tmp_path):
    from src.trajectory_analysis import analyze

    spec, field = synthetic(tmp_path)
    out = tmp_path / "analysis"
    out.mkdir()
    start = 7
    reference = field.arrays["temperature"][start : start + 25]
    # 合成预测恒高 2 K。初值故意异常，必须从评价中排除。
    values = reference + 2
    values[0] = -1000
    np.save(out / "prediction_normalized.npy", values)
    validation = {"dataset_spec": spec["field"], "processed_directory": str(tmp_path)}
    execution = {
        "start_h": start,
        "completed_steps": 24,
        "requested_steps": 24,
        "normalization": {"statistics": {"temperature": {"mean": 0, "std": 1}}},
        "successful": True,
        "failure": None,
        "timing": {"gpu": None, "rollout_wall_seconds": 1, "mean_step_forward_seconds": 0},
    }
    for name, data in (("data_validation", validation), ("execution", execution)):
        (out / f"{name}.json").write_text(json.dumps(data), encoding="utf8")
    analyze(out)
    metrics = json.loads((out / "summary.json").read_text(encoding="utf8"))["global"]
    assert metrics["elements"] == 24 * 512
    # float64 加减及归约，留出约 50 个单位舍入误差。
    assert metrics["rmse_k"] == pytest.approx(2, rel=0, abs=1e-14)
    with np.load(out / "rollout_predictions.npz") as archive:
        np.testing.assert_array_equal(archive["time_h"], np.arange(7, 32))
