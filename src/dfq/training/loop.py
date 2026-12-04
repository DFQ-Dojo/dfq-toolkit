"""The quantization-aware training loop.

`train` runs `epochs` passes over `batches`. Each step calls `objective(images, targets)`, which
returns loss terms including their sum, `"loss"`, and backpropagates the sum. Gradients
accumulate until the nominal batch size is reached, then the optimizer steps, after averaging
gradients over processes and clipping their norm. Every `validate_every` epochs and after the
last, `evaluate` scores the EMA network (or the network, without EMA); the best and last weights
are saved in `run_dir`, and training stops once the score has not improved for `patience` epochs.

After every epoch, `run_dir/state.pt` holds everything needed to go on: the weights, the average,
the optimizer, the step counters, the records and the random states. With `resume`, `train`
starts from it, so a run killed between epochs loses at most the epoch it was in.
"""

import math
import random
from collections.abc import Callable, Iterable, Sequence, Sized
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn

from dfq.common import distributed
from dfq.detection import Detector, Targets, targets_to
from dfq.training.ema import averaged_copy, update_average
from dfq.training.optim import (
    OptimizerConfig,
    ScheduleConfig,
    WarmupConfig,
    build_optimizer,
    epoch_factor,
    set_rates,
)

Objective = Callable[[Tensor, Sequence[Targets]], dict[str, Tensor]]
Evaluate = Callable[[nn.Module], float]
Batch = tuple[Tensor, list[Targets]]


class ProcessReduction(StrEnum):
    """How the gradients of several processes combine: `mean`, or `sum` as YOLO does."""

    MEAN = "mean"
    SUM = "sum"


class EmaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decay: float = 0.9999
    tau: float = 2000.0


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    epochs: int
    optimizer: OptimizerConfig
    schedule: ScheduleConfig = ScheduleConfig()
    warmup: WarmupConfig = WarmupConfig()
    nominal_batch_size: int | None = None
    grad_clip: float | None = None
    ema: EmaConfig | None = None
    amp: bool = False
    patience: int | None = None
    process_reduction: ProcessReduction = ProcessReduction.MEAN
    validate_every: Annotated[int, Field(ge=1)] = 1


class EpochRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epoch: int
    lr: float
    losses: dict[str, float]
    score: float | None


def detection_objective(detector: Detector) -> Objective:
    """The detector's own losses and their sum, for training without distillation."""

    def objective(images: Tensor, targets: Sequence[Targets]) -> dict[str, Tensor]:
        losses = detector.losses(images, targets)
        total = torch.stack(list(losses.values())).sum()
        return {**losses, "loss": total}

    return objective


def accumulation(step: int, batch_size: int, config: TrainConfig) -> int:
    """How many batches to accumulate before an optimizer step; it grows during warm-up."""
    if config.nominal_batch_size is None:
        return 1
    full = config.nominal_batch_size / (batch_size * distributed.world_size())
    if step < config.warmup.iterations:
        full = 1 + (full - 1) * step / config.warmup.iterations
    return max(1, round(full))


def optimizer_step(
    network: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: TrainConfig,
) -> None:
    distributed.average_gradients(network)
    if config.process_reduction is ProcessReduction.SUM:
        for parameter in network.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(distributed.world_size())
    scaler.unscale_(optimizer)
    if config.grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=config.grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()


def save(network: nn.Module, path: Path) -> None:
    if distributed.is_main():
        torch.save(network.state_dict(), path)


class Progress(BaseModel):
    """Where training stands after an epoch: the counters that `state.pt` saves besides tensors."""

    model_config = ConfigDict(extra="forbid")

    epoch: int = -1
    step: int = 0
    updates: int = 0
    since_update: int = 0
    best_score: float = -math.inf
    best_epoch: int = 0
    records: list[EpochRecord] = []


def save_state(
    path: Path,
    progress: Progress,
    network: nn.Module,
    average: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> None:
    if not distributed.is_main():
        return
    state = {
        "progress": progress.model_dump(),
        "network": network.state_dict(),
        "average": average.state_dict() if average is not None else None,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python_rng": random.getstate(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_state(
    path: Path,
    network: nn.Module,
    average: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> Progress:
    device = next(network.parameters()).device
    state = torch.load(path, map_location=device, weights_only=False)
    network.load_state_dict(state["network"])
    if average is not None:
        average.load_state_dict(state["average"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    random.setstate(state["python_rng"])
    return Progress.model_validate(state["progress"])


def scores_after(epoch: int, config: TrainConfig) -> bool:
    return (epoch + 1) % config.validate_every == 0 or epoch + 1 == config.epochs


def train(
    network: nn.Module,
    objective: Objective,
    batches: Iterable[Batch],
    config: TrainConfig,
    evaluate: Evaluate | None,
    run_dir: Path,
    resume: bool = False,
) -> list[EpochRecord]:
    """Train `network` in place; return one record per epoch. `batches` is iterated per epoch.

    With `resume` and a `state.pt` in `run_dir`, training continues after its last epoch.
    """
    per_epoch = len(batches) if isinstance(batches, Sized) else 0
    warmup_iterations = max(config.warmup.iterations, round(config.warmup.epochs * per_epoch))
    warmup = config.warmup.model_copy(update={"iterations": warmup_iterations})
    config = config.model_copy(update={"warmup": warmup})
    device = next(network.parameters()).device
    optimizer = build_optimizer(network, config.optimizer)
    scaler = torch.amp.GradScaler(device.type, enabled=config.amp)
    average = averaged_copy(network) if config.ema is not None else None
    state_path = run_dir / "state.pt"
    progress = Progress()
    if resume and state_path.exists():
        progress = load_state(state_path, network, average, optimizer, scaler)
    records = list(progress.records)
    best_score, best_epoch = progress.best_score, progress.best_epoch
    step, updates, since_update = progress.step, progress.updates, progress.since_update
    stopped = (
        config.patience is not None
        and progress.epoch >= 0
        and progress.epoch - best_epoch >= config.patience
    )
    first = config.epochs if stopped else progress.epoch + 1
    for epoch in range(first, config.epochs):
        target_lr = config.optimizer.lr * epoch_factor(config.schedule, epoch, config.epochs)
        network.train()
        sums: dict[str, float] = {}
        count = 0
        for images, targets in batches:
            set_rates(optimizer, config.optimizer, config.warmup, target_lr, step)
            on_device = [targets_to(t, device) for t in targets]
            with torch.autocast(device.type, enabled=config.amp):
                terms = objective(images.to(device), on_device)
            scaler.scale(terms["loss"]).backward()
            since_update += 1
            if since_update >= accumulation(step, images.shape[0], config):
                optimizer_step(network, optimizer, scaler, config)
                since_update = 0
                updates += 1
                if average is not None and config.ema is not None:
                    update_average(average, network, updates, config.ema.decay, config.ema.tau)
            for name, value in terms.items():
                sums[name] = sums.get(name, 0.0) + value.item()
            count += 1
            step += 1
        evaluated = average if average is not None else network
        scored = evaluate is not None and scores_after(epoch, config)
        score = evaluate(evaluated) if evaluate is not None and scored else None
        means = {name: total / max(count, 1) for name, total in sums.items()}
        records.append(EpochRecord(epoch=epoch, lr=target_lr, losses=means, score=score))
        save(evaluated, run_dir / "last.pt")
        if score is not None and score > best_score:
            best_score, best_epoch = score, epoch
            save(evaluated, run_dir / "best.pt")
        progress = Progress(
            epoch=epoch,
            step=step,
            updates=updates,
            since_update=since_update,
            best_score=best_score,
            best_epoch=best_epoch,
            records=records,
        )
        save_state(state_path, progress, network, average, optimizer, scaler)
        if config.patience is not None and epoch - best_epoch >= config.patience:
            break
    return records
