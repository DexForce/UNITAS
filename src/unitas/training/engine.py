"""Optimizer updates, checkpoint cadence and validation scheduling."""

import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from unitas.inference.runtime import move_batch

from .checkpoint import save_checkpoint
from .reporting import log_step
from .validation import evaluate


def train_loop(
    model,
    raw_model,
    optimizer,
    iterator,
    config,
    *,
    validation,
    dataset,
    output,
    device,
    rank,
    world,
    step,
    logger,
):
    start = time.monotonic()
    if config.model.use_frustum_pe_routing:
        clips_per_epoch = sum(
            reader.clip_count(i)
            for reader, episodes in zip(dataset.datasets, dataset.episodes)
            for i in episodes
        )
        global_batch = config.batch_size * world * config.gradient_accumulation
    while step < config.max_steps:
        if config.model.use_frustum_pe_routing:
            # The weighted stream has no epoch boundary. Count consumed clips on resume too.
            raw_model.decoder.visual_position_embedding.train_epoch = (
                step * global_batch / clips_per_epoch
            )
        scale = min(1.0, (step + 1) / config.warmup_steps) if config.warmup_steps else 1.0
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * scale
        optimizer.zero_grad(set_to_none=True)
        metrics = {}
        for micro in range(config.gradient_accumulation):
            batch = move_batch(next(iterator), device)
            synchronize = micro == config.gradient_accumulation - 1
            context = model.no_sync() if world > 1 and not synchronize else nullcontext()
            with context:
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=config.precision == "bf16"
                ):
                    losses = model(batch)
                    loss = losses["loss"] / config.gradient_accumulation
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
            for key, value in losses.items():
                metrics[key] = (
                    metrics.get(key, 0.0) + value.detach().float() / config.gradient_accumulation
                )
        if isinstance(model, FSDP):
            norm = model.clip_grad_norm_(config.grad_clip)
        else:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient at step {step}")
        optimizer.step()
        step += 1
        records = []
        if step % config.log_every == 0 or step == 1:
            if world > 1:
                for value in metrics.values():
                    dist.all_reduce(value)
                    value.div_(world)
            if rank == 0:
                record = dict(
                    step=step,
                    split="train",
                    seconds=round(time.monotonic() - start, 2),
                    **{key: value.item() for key, value in metrics.items()},
                    **{f"lr_{group['name']}": group["lr"] for group in optimizer.param_groups},
                )
                records.append(record)
        if step % config.save_every == 0 or step == config.max_steps:
            save_checkpoint(model, raw_model, optimizer, config, step, output, dataset.fingerprint)
        if validation is not None and (step % config.eval_every == 0 or step == config.max_steps):
            metrics = evaluate(model, validation, config, raw_model.args, device, rank, world)
            if rank == 0:
                records.append({"step": step, "split": "val", **metrics})
        log_step(output, logger, step, records)
