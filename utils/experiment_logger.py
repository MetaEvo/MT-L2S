from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch.utils.tensorboard.writer import SummaryWriter

try:
    import wandb
except ImportError:  # pragma: no cover - optional dependency
    wandb = None


def _to_python(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().item()
        return value.detach().float().mean().item()
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        return float(value.mean())
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _to_tensorboard_hparam(value: Any) -> Any:
    value = _to_python(value)
    if value is None:
        return "None"
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return ",".join(f"{key}:{_to_tensorboard_hparam(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return ",".join(str(_to_tensorboard_hparam(item)) for item in value)
    return str(value)


def _to_numpy(values: Any) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    return np.asarray(values)


@dataclass
class ExperimentLogger:
    tb_logger: SummaryWriter | None = None
    wandb_run: Any | None = None

    def add_scalar(self, tag: str, scalar_value: Any, global_step: int | None = None) -> None:
        if self.tb_logger is not None:
            self.tb_logger.add_scalar(tag, scalar_value, global_step)
        if self.wandb_run is not None:
            self.wandb_run.log({tag: _to_python(scalar_value)}, step=global_step)

    def add_scalars(self, main_tag: str, tag_scalar_dict: Mapping[str, Any], global_step: int | None = None) -> None:
        if self.tb_logger is not None:
            self.tb_logger.add_scalars(main_tag, tag_scalar_dict, global_step)
        if self.wandb_run is not None:
            self.wandb_run.log(
                {f"{main_tag}/{key}": _to_python(value) for key, value in tag_scalar_dict.items()},
                step=global_step,
            )

    def add_histogram(self, tag: str, values: Any, global_step: int | None = None, bins: str = "auto") -> None:
        if self.tb_logger is not None:
            self.tb_logger.add_histogram(tag, values, global_step, bins=bins)
        if self.wandb_run is not None:
            self.wandb_run.log({tag: wandb.Histogram(_to_numpy(values))}, step=global_step)

    def add_hparams(self, hparam_dict: Mapping[str, Any], metric_dict: Mapping[str, Any]) -> None:
        if self.tb_logger is not None:
            tb_hparams = {key: _to_tensorboard_hparam(value) for key, value in hparam_dict.items()}
            tb_metrics = {key: _to_tensorboard_hparam(value) for key, value in metric_dict.items()}
            self.tb_logger.add_hparams(tb_hparams, tb_metrics)
        if self.wandb_run is not None:
            self.wandb_run.config.update({key: _to_python(value) for key, value in hparam_dict.items()}, allow_val_change=True)
            if metric_dict:
                self.wandb_run.summary.update({key: _to_python(value) for key, value in metric_dict.items()})

    def flush(self) -> None:
        if self.tb_logger is not None:
            self.tb_logger.flush()

    def close(self) -> None:
        if self.tb_logger is not None:
            self.tb_logger.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()


def create_experiment_logger(opts, log_dir: str, rank: int = 0) -> ExperimentLogger | None:
    tb_logger = None
    if not opts.no_tb and (not opts.distributed or rank == 0):
        from torch.utils.tensorboard.writer import SummaryWriter
        tb_logger = SummaryWriter(log_dir=log_dir)

    wandb_run = None
    if getattr(opts, "wandb", False) and (not opts.distributed or rank == 0):
        if wandb is None:
            raise RuntimeError("wandb is enabled, but the wandb package is not installed. Install it with python -m pip install wandb.")

        config = vars(opts).copy()
        if isinstance(config.get("val_dataset"), list):
            config["val_dataset"] = ",".join(config["val_dataset"])

        init_kwargs = {
            "project": opts.wandb_project,
            "name": opts.wandb_name or opts.run_name,
            "config": config,
            "dir": log_dir,
            "mode": opts.wandb_mode,
        }
        if opts.wandb_entity:
            init_kwargs["entity"] = opts.wandb_entity
        if opts.wandb_group:
            init_kwargs["group"] = opts.wandb_group
        if opts.wandb_tags:
            init_kwargs["tags"] = opts.wandb_tags

        wandb_run = wandb.init(**init_kwargs)

    if tb_logger is None and wandb_run is None:
        return None
    return ExperimentLogger(tb_logger=tb_logger, wandb_run=wandb_run)
