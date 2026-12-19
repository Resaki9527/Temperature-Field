"""统一绝对温度 PINO 实验入口。默认只检查，正式计算须逐阶段显式启动。"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess

import torch
from torch.utils.data import DataLoader, Subset

from src.dataset import DataBundle, file_sha256
from src.experiment_data import dataset_settings, make_bundle, open_field, settings
from src.fno_official import FNOConfig, OfficialFNO1d
from src.normalization import Normalizer
from src.pde_loss import PINOTemperatureLoss
from src.rollout_loss import WindowDataset, gradient_probe
from src.train import (
    TrainConfig,
    configure_randomness,
    create_run_directory,
    fit,
    road_signature,
    write_json,
)

TRAIN_KEYS = """dataset train_hours validation_hours output_root device chunk_steps
stage1_epochs stage2_epochs batch_size seed stage1_learning_rate stage2_learning_rate
lambda_asphalt lambda_pde lambda_rollout rollout_steps early_stopping_patience"""
PREDICT_KEYS = "dataset model_run output_root start_h steps chunk_steps"


def _number(value: float, minimum: float = 0) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= minimum


def load_plan(path: Path, *, prediction: bool = False) -> dict:
    """校验完整实验计划，时间和窗口单位为小时，权重无量纲。无文件写入。"""
    spec = settings(path, PREDICT_KEYS if prediction else TRAIN_KEYS)
    data = dataset_settings(Path(spec["dataset"]))
    spec["field"] = data
    count = data["time_nodes"] - 1
    if not Path(spec["output_root"]).resolve().is_relative_to(Path("results").resolve()):
        raise ValueError("输出限于 results")
    if type(spec["chunk_steps"]) is not int or spec["chunk_steps"] < 24:
        raise ValueError("分块至少覆盖 24 h 冒烟前缀")
    if prediction:
        start, steps = spec["start_h"], spec["steps"]
        if (
            type(start) is not int
            or type(steps) is not int
            or start < 0
            or steps < 24
            or start + steps > count
        ):
            raise ValueError("预测区间越界或不足 24 h")
        return spec
    for k in (
        "train_hours",
        "validation_hours",
        "stage1_epochs",
        "stage2_epochs",
        "batch_size",
        "rollout_steps",
        "early_stopping_patience",
        "seed",
    ):
        if type(spec[k]) is not int or spec[k] < int(k != "seed"):
            raise ValueError(f"整数参数非法 {k}")
    if spec["seed"] >= 2**32 or spec["device"] not in ("cpu", "cuda"):
        raise ValueError("随机种子或设备非法")
    train, val = spec["train_hours"], spec["validation_hours"]
    if train + val > count - 24 or not 2 <= spec["rollout_steps"] <= min(train, val):
        raise ValueError("窗口超出划分或留出不足 24 h")
    for k in ("lambda_asphalt", "lambda_pde", "lambda_rollout"):
        if not _number(spec[k]):
            raise ValueError(f"权重非法 {k}")
    for k in ("stage1_learning_rate", "stage2_learning_rate"):
        if k == "stage2_learning_rate" and spec[k] == "best_stage1_epoch_learning_rate":
            continue
        if not _number(spec[k], TrainConfig().min_learning_rate):
            raise ValueError(f"学习率非法 {k}")
    return spec


def effective_config(
    spec: dict,
    directory: Path,
    parent: Path | None = None,
    best_lr: float | None = None,
    smoke: bool = False,
) -> TrainConfig:
    """将实验配置解析为实际训练参数，第二阶段仅从最佳模型继承权重及指定学习率。"""
    stage = "stage2" if parent else "stage1"
    lr = spec[stage + "_learning_rate"]
    if lr == "best_stage1_epoch_learning_rate":
        lr = best_lr
    if not _number(lr, TrainConfig().min_learning_rate):
        raise ValueError("缺少有效最佳轮学习率")
    cfg = TrainConfig(
        batch_size=spec["batch_size"],
        seed=spec["seed"],
        residual_prediction=False,
        device=spec["device"],
        lambda_pde=spec["lambda_pde"],
        lambda_asphalt=spec["lambda_asphalt"],
        early_stopping_patience=spec["early_stopping_patience"],
        learning_rate=lr,
        epochs=min(2, spec[stage + "_epochs"]) if smoke else spec[stage + "_epochs"],
        normalization_path=str(directory / "normalization.json"),
        data_path=spec["field"]["path"],
        bottom_boundary_deg_c=spec["field"]["bottom_deg_c"],
        output_root=str(directory),
    )
    # 先校验共同网络与优化器约束。窗口由 load_plan 校验，旧 CLI 的固定案例限制保持原样。
    cfg.validate()
    if parent:
        cfg.initial_checkpoint = str(parent / "best.pt")
        cfg.lambda_rollout = spec["lambda_rollout"]
        cfg.rollout_steps = spec["rollout_steps"]
    return cfg


def _signature(cfg, bundle, model, mode, spec):
    sig = road_signature(cfg, bundle, model, mode)
    sig["plan"] = spec
    for name in ("experiment.py", "experiment_data.py", "rollout_loss.py", "process.py", "migration.py"):
        path = Path("src") / name
        sig["code_sha256"][str(path)] = file_sha256(path)
    return sig


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def load_parent(parent: Path, stage: str, spec: dict, bundle: DataBundle, model: OfficialFNO1d) -> float:
    """验证阶段和完整签名，严格载入最佳模型，返回该轮学习率。"""
    run = _read(parent / "run_config.json")
    summary = _read(parent / "summary.json")
    if (
        run["stage"] != stage
        or run["mode"] != "train"
        or summary["interrupted"]
        or summary["status"] not in ("completed", "early_stopped")
        or not summary["input_hashes_unchanged"]
    ):
        raise ValueError("父实验未完成正式阶段或输入变化")
    cfg = TrainConfig(**{**run["config"], "n_modes": tuple(run["config"]["n_modes"])})
    saved = torch.load(parent / "best.pt", map_location="cpu", weights_only=True)
    if (
        saved["signature"] != _signature(cfg, bundle, model, "train", spec)
        or saved["epoch"] != summary["best_epoch"]
    ):
        raise ValueError("最佳轮或训练签名不符")
    model.load_state_dict(saved["model"], strict=True)
    return saved["history"][saved["epoch"] - 1]["learning_rate"]


def _snapshot(out, paths):
    for name in set(paths):
        path = Path(name)
        target = out / "source_snapshot" / path.resolve().relative_to(Path.cwd().resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        out / "version.json",
        {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "working_tree": subprocess.check_output(
                ["git", "status", "--short"], text=True
            ).splitlines(),
            "lock_sha256": file_sha256("uv.lock"),
        },
    )


def train_stage(
    spec: dict,
    bundle: DataBundle,
    model: OfficialFNO1d,
    config_path: Path,
    parent: Path | None,
    resume: Path | None,
    smoke: bool,
) -> Path:
    """执行一个独立阶段。输入为已划分样本及绝对场模型，返回全新运行目录。"""
    best_lr = load_parent(parent, "stage1", spec, bundle, model) if parent else None
    mode = "smoke" if smoke else "train"
    stage = "stage2" if parent else "stage1"
    out = create_run_directory(Path(spec["output_root"]) / stage, mode)
    print(f"RUN_DIRECTORY={out}", flush=True)
    cfg = effective_config(spec, out, parent, best_lr, smoke)
    bundle.normalizer.save(out / "normalization.json")
    if resume:
        # 签名绑定首次拟合路径。多次续训均追溯同一来源，并逐字节核对新目录副本。
        origin = _read(resume.parent / "run_config.json")["config"]["normalization_path"]
        if file_sha256(origin) != file_sha256(out / "normalization.json"):
            raise ValueError("续训统计量与首次拟合文件不一致")
        cfg.normalization_path = origin
    sig = _signature(cfg, bundle, model, mode, spec)
    loaders = {}
    for key, limit in (("train", 32), ("val", 16)):
        dataset = bundle.datasets[key]
        if parent:
            dataset = WindowDataset(dataset, cfg.rollout_steps)
        if smoke:
            dataset = Subset(dataset, range(min(limit, len(dataset))))
        shuffle = key == "train" and not smoke
        loaders[key] = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(cfg.seed) if shuffle else None,
        )
    write_json(
        out / "run_config.json",
        {
            "stage": stage,
            "mode": mode,
            "config": asdict(cfg),
            "signature": sig,
            "test_set_used": False,
            "sample_counts": {k: len(v.dataset) for k, v in loaders.items()},
        },
    )
    _snapshot(
        out,
        [
            *sig["code_sha256"],
            config_path,
            spec["dataset"],
            spec["field"]["structure"],
            "pyproject.toml",
            "uv.lock",
        ],
    )
    a = bundle.data.arrays
    stat = bundle.normalizer.statistics["temperature"]
    criterion = PINOTemperatureLoss(
        torch.tensor(a["asphalt_mask"].copy()),
        cfg.lambda_asphalt,
        a["depth"],
        stat.mean,
        stat.std,
        cfg.lambda_pde,
    )
    if parent:
        criterion.lambda_rollout = cfg.lambda_rollout
        probe = next(iter(DataLoader(Subset(loaders["train"].dataset, [0]), batch_size=1)))
        device = torch.device(cfg.device)
        write_json(
            out / "gradient_diagnostics.json",
            gradient_probe(model.to(device), criterion.to(device), probe, device, cfg.lambda_rollout),
        )
    bottom = float(bundle.normalizer.normalize("temperature", cfg.bottom_boundary_deg_c))
    summary = fit(
        model,
        loaders["train"],
        loaders["val"],
        criterion,
        stat.std,
        0,
        len(a["depth"]) - 1,
        cfg,
        out,
        sig,
        resume,
        bottom_reference_normalized=bottom,
    )
    summary["input_hashes_unchanged"] = open_field(spec["field"]).sha256 == bundle.data.sha256
    write_json(out / "summary.json", summary)
    return out


def main() -> None:
    """命令行只运行明确指定的单个步骤，不自动等待、续训或执行后续任务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--action",
        choices=("check", "stage1", "stage2", "evaluate", "predict", "check-prediction"),
        default="check",
    )
    parser.add_argument("--mode", choices=("smoke", "train"))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    predict = args.action in ("predict", "check-prediction")
    training = args.action in ("stage1", "stage2")
    if bool(args.parent) != (args.action in ("stage2", "evaluate")):
        parser.error("仅 stage2 和 evaluate 必须提供 --parent")
    if not training and (args.resume or args.mode):
        parser.error("--resume 和 --mode 仅用于训练")
    spec = load_plan(args.config, prediction=predict)
    field = open_field(spec["field"])
    if args.action in ("check", "check-prediction"):
        if predict:
            from src.continuous_prediction import load_frozen

            load_frozen(spec)
        print(json.dumps({"shape": field.arrays["temperature"].shape, "plan": spec}, indent=2))
        return
    if predict:
        from src.continuous_prediction import predict_frozen

        print(predict_frozen(spec, field))
        return
    configure_randomness(spec["seed"])
    source = args.resume.parent if args.resume else args.parent
    norm = Normalizer.load(source / "normalization.json") if source else None
    bundle = make_bundle(field, spec, norm)
    model = OfficialFNO1d(FNOConfig(residual=False))
    if training:
        train_stage(spec, bundle, model, args.config, args.parent, args.resume, args.mode != "train")
    else:
        load_parent(args.parent, "stage2", spec, bundle, model)
        from src.continuous_prediction import evaluate_frozen

        print(evaluate_frozen(spec, bundle, model, args.parent))


if __name__ == "__main__":
    main()
