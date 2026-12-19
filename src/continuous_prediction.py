"""独立于真实未来温度的分块raw绝对场递推，块间仅传预测状态。"""

from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import torch
import json
from src.dataset import WEATHER_NAMES, FieldData, DataBundle, file_sha256, prepare_data_loaders
from src.train import TrainConfig, configure_randomness, create_run_directory, road_signature
from src.fno_official import FNOConfig, OfficialFNO1d
from src.trajectory_analysis import analyze, statistics, rows
from src.normalization import Normalizer
from src.rollout import rollout_normalized
from src.train import write_json


def continuous_prediction(
    model: torch.nn.Module,
    norm: Normalizer,
    initial_deg_c: np.ndarray,
    weather: dict,
    depth_m: np.ndarray,
    time_h: np.ndarray,
    out: Path,
    *,
    chunk_steps: int = 720,
    device: str = "cuda",
) -> dict:
    """仅初值(N,) degC和已对齐气象(H+1,)输入，保存标准化绝对预测(H+1,N)。"""
    if type(chunk_steps) is not int or chunk_steps < 24:
        raise ValueError("分块长度须至少为24小时")
    if "raw" in {p.lower() for p in out.resolve().parts} or any(out.iterdir()):
        raise ValueError("预测需新的空输出目录，禁止写入原始目录")
    if not np.array_equal(np.diff(time_h), np.ones(len(time_h) - 1)) or len(time_h) < 25:
        raise ValueError("递推需要连续小时且至少24步")
    if any(len(v) != len(time_h) for v in weather.values()) or set(weather) != set(WEATHER_NAMES):
        raise ValueError("气象形状或变量不符")

    def tensor(v):
        return torch.tensor(v, dtype=torch.float32, device=device)

    forcing = np.stack([norm.normalize(k, weather[k]) for k in WEATHER_NAMES], axis=-1).astype(
        np.float32
    )
    z = tensor(norm.normalize_depth(depth_m))
    state = tensor(norm.normalize("temperature", initial_deg_c))[None, None]
    model.eval()
    smoke = rollout_normalized(model, state, tensor(forcing[:25])[None], z, warmup_steps=10)
    if smoke.failure:
        raise ValueError("短程预测非有限")
    write_json(out / "smoke.json", {"completed_steps": 24, "finite": True, "timing": smoke.timing})
    path = out / "prediction_normalized.npy"
    if path.exists():
        raise FileExistsError(path)
    pred = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(len(time_h), len(depth_m)))
    pred[0] = state[0, 0].cpu().numpy()
    done = 0
    failure = None
    forward = 0.0
    peak = 0
    reserved = 0
    started = time.perf_counter()
    while done < len(time_h) - 1:
        end = min(done + chunk_steps, len(time_h) - 1)
        result = rollout_normalized(
            model, state, tensor(forcing[done : end + 1])[None], z, warmup_steps=1
        )
        n = result.timing["completed_steps"]
        pred[done + 1 : done + n + 1] = result.temperature_normalized[0, 1:]
        if (
            done == 0
            and not result.failure
            and not np.array_equal(pred[:25], smoke.temperature_normalized[0])
        ):
            raise ValueError("smoke前缀不一致")
        forward += result.timing["model_forward_seconds"]
        peak = max(peak, result.timing["gpu_peak_allocated_bytes"])
        reserved = max(reserved, result.timing["gpu_peak_reserved_bytes"])
        done += n
        if result.failure:
            x = torch.cat(
                (
                    tensor(pred[done])[None, None],
                    tensor(forcing[done : done + 2].reshape(1, 6, 1)).expand(1, 6, len(depth_m)),
                    z[None, None],
                ),
                1,
            )
            with torch.inference_mode():
                bad = model(x).cpu().numpy()[0, 0]
            failure = {
                **result.failure,
                "time_h": int(time_h[done + 1]),
                "depth_m": depth_m[~np.isfinite(bad)].tolist(),
            }
            np.savez(
                out / "nonfinite_failure.npz",
                output=bad,
                previous_prediction_normalized=pred[done],
                depth_m=depth_m,
                weather_current_physical=np.array([weather[k][done] for k in WEATHER_NAMES]),
                weather_next_physical=np.array([weather[k][done + 1] for k in WEATHER_NAMES]),
            )
            break
        state = tensor(pred[done])[None, None]
    pred.flush()
    elapsed = time.perf_counter() - started
    return {
        "completed_steps": done,
        "requested_steps": len(time_h) - 1,
        "start_h": int(time_h[0]),
        "failure": failure,
        "successful": done == len(time_h) - 1,
        "normalization": norm.to_dict(),
        "timing": {
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "rollout_wall_seconds": elapsed,
            "model_forward_seconds": forward,
            "mean_step_forward_seconds": forward / max(done, 1),
            "peak_allocated_bytes": peak,
            "peak_reserved_bytes": reserved,
            "chunk_steps": chunk_steps,
            "chunk_initialization": "previous prediction only",
            "warmup_per_chunk": 1,
            "COMSOL_solver_time": None,
        },
    }


def _trajectory(out, spec, field, model, norm, parent, start, steps, device):
    """初值只读一次，气象含起止两个端点，轨迹起点不计入误差。"""
    arrays = field.arrays
    selection = slice(start, start + steps + 1)
    digest = file_sha256(parent / "best.pt")
    execution = continuous_prediction(
        model,
        norm,
        arrays["temperature"][start].copy(),
        {k: arrays[k][selection] for k in WEATHER_NAMES},
        arrays["depth"],
        arrays["time"][selection],
        out,
        chunk_steps=spec["chunk_steps"],
        device=device,
    )
    if digest != file_sha256(parent / "best.pt"):
        raise ValueError("模型文件变化")
    execution.update(
        checkpoint_sha256=digest, normalization_sha256=file_sha256(parent / "normalization.json")
    )
    write_json(out / "execution.json", execution)
    write_json(
        out / "run_config.json",
        {
            "plan": spec,
            "checkpoint": str(parent / "best.pt"),
            "start_h": start,
            "steps": steps,
            "raw": True,
            "initial_truth_only": True,
            "code_sha256": {str(p): file_sha256(p) for p in Path("src").glob("*.py")},
        },
    )
    validation = dict(field.acceptance) if field.source_path.suffix == ".json" else {}
    validation.update(dataset_spec=spec["field"], processed_directory=str(field.source_path.parent))
    write_json(out / "data_validation.json", validation)
    norm.save(out / "normalization.json")
    if not execution["successful"]:
        raise ValueError(f"递推未完成，已保留失败记录 {out}")
    analyze(out)


def load_frozen(spec: dict) -> tuple[OfficialFNO1d, Normalizer, str]:
    """检查正式模型、最佳轮及冻结统计量，返回严格加载的模型、归一化参数和设备。"""
    parent = Path(spec["model_run"])
    run = json.loads((parent / "run_config.json").read_text(encoding="utf8"))
    config = run["config"]
    cfg = TrainConfig(**{**config, "n_modes": tuple(config["n_modes"])})
    if cfg.residual_prediction or cfg.bottom_boundary_deg_c != spec["field"]["bottom_deg_c"]:
        raise ValueError("模型输出或底边界不匹配")
    configure_randomness(cfg.seed)
    norm = Normalizer.load(parent / "normalization.json")
    model = OfficialFNO1d(FNOConfig(residual=False))
    if "plan" in run.get("signature", {}):
        from src.experiment import load_parent
        from src.experiment_data import make_bundle, open_field

        plan = run["signature"]["plan"]
        bundle = make_bundle(open_field(plan["field"]), plan, norm)
        load_parent(parent, "stage2", plan, bundle, model)
    else:
        cfg.validate()
        bundle = prepare_data_loaders(
            cfg.data_path, normalizer=norm, migration_config="experiments/migration/migration_20261217.json"
        )
        saved = torch.load(parent / "best.pt", weights_only=True, map_location="cpu")
        summary = json.loads((parent / "summary.json").read_text(encoding="utf8"))
        if (
            saved["signature"] != road_signature(cfg, bundle, model)
            or saved["epoch"] != summary["best_epoch"]
            or summary["interrupted"]
            or summary["status"] not in ("completed", "early_stopped")
        ):
            raise ValueError("模型签名或最佳轮不符")
        model.load_state_dict(saved["model"], strict=True)
    return model, norm, cfg.device


def predict_frozen(spec: dict, field: FieldData) -> Path:
    """冻结绝对场模型及原统计量，在指定逐时场上递推并评价。"""
    parent = Path(spec["model_run"])
    model, norm, device = load_frozen(spec)
    out = create_run_directory(Path(spec["output_root"]), "prediction")
    _trajectory(
        out, spec, field, model.to(device).eval(), norm, parent, spec["start_h"], spec["steps"], device
    )
    return out


def evaluate_frozen(spec: dict, bundle: DataBundle, model: OfficialFNO1d, parent: Path) -> Path:
    """冻结单步真值输入及全程、留出段自主预测，误差单位 K，输出到独立目录。"""
    output = create_run_directory(Path(spec["output_root"]), "evaluation")
    device = spec["device"]
    model.to(device).eval()
    norm, arrays = bundle.normalizer, bundle.data.arrays
    write_json(
        output / "provenance.json",
        {
            "checkpoint": str(parent / "best.pt"),
            "sha256": file_sha256(parent / "best.pt"),
            "plan": spec,
            "test_tuning": False,
        },
    )
    nodes = len(arrays["depth"])
    single = {}
    teacher_started = time.perf_counter()
    for split in ("val", "test"):
        dataset = bundle.datasets[split]
        ids = dataset.target_indices
        prediction = np.lib.format.open_memmap(
            output / (split + "_teacher_normalized.npy"),
            mode="w+",
            dtype="float32",
            shape=(len(ids), nodes),
        )
        offset = 0
        with torch.inference_mode():
            for batch in bundle.loaders[split]:
                actual = model(batch["input"].to(device)).cpu().numpy()[:, 0]
                if not np.isfinite(actual).all():
                    raise ValueError("单步非有限")
                prediction[offset : offset + len(actual)] = actual
                offset += len(actual)
        error = norm.inverse("temperature", prediction.astype(float)) - arrays["temperature"][ids]
        masks = {
            "global": slice(None),
            "asphalt": arrays["asphalt_mask"],
            "base": arrays["layer_id"] == 2,
            "subbase": arrays["layer_id"] == 3,
            "subgrade": arrays["layer_id"] == 4,
            "bottom": np.arange(nodes) == nodes - 1,
            "surface": np.arange(nodes) == 0,
        }
        single[split] = {
            "targets_h": [int(ids[0]), int(ids[-1])],
            "samples": len(ids),
            "regions": {k: statistics(error[:, m]) for k, m in masks.items()},
        }
        winter = []
        for year in range(1, (len(arrays["time"]) - 2) // 8760 + 2):
            select = (ids >= (year - 1) * 8760 + 1) & (ids <= (year - 1) * 8760 + 2500)
            if select.any():
                for region, m in masks.items():
                    winter.append(
                        {
                            "year": year,
                            "region": region,
                            "range": "annual_hours_1_2500",
                            **statistics(error[select][:, m]),
                        }
                    )
        rows(output / (split + "_teacher_winter_metrics.csv"), winter)
        prediction.flush()
        del prediction, error
    write_json(
        output / "single_step.json",
        {
            "frozen_model": single,
            "teacher_forcing_current_truth": True,
            "elapsed_seconds": time.perf_counter() - teacher_started,
        },
    )

    last = len(arrays["time"]) - 1
    for name, start in (("full", 0), ("heldout", int(bundle.datasets["test"].target_indices[0]) - 1)):
        out = output / name
        out.mkdir()
        _trajectory(out, spec, bundle.data, model, norm, parent, start, last - start, device)
    write_json(output / "summary.json", {"status": "complete", "manual_acceptance": "pending"})
    return output
