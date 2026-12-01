"""Open-loop trajectory validation on reserved episodes."""

import torch
import torch.distributed as dist

from unitas.inference.runtime import move_batch

from .data.collate import custom_collate_fn
from .data.stream import sample_rng


@torch.no_grad()
def evaluate(model, dataset, config, args, device, rank, world):
    was_training = model.training
    model.eval()
    results = {}
    try:
        with torch.random.fork_rng(devices=[device.index]):
            for domain in sorted({spec.domain for spec in config.datasets}):
                clips = dataset.evaluation_clips(domain, config.eval_samples)
                if not clips:
                    continue
                totals = {}
                # All ranks execute the same number of wrapped forwards for FSDP.
                for offset in range(0, len(clips), world):
                    index = offset + rank
                    source, episode, start = clips[min(index, len(clips) - 1)]
                    seed = config.split_seed + min(index, len(clips) - 1)
                    with sample_rng(seed):
                        batch = custom_collate_fn(
                            [dataset.load_clip(source, episode, start)], args=args
                        )
                    batch = move_batch(batch, device)
                    torch.random.default_generator.manual_seed(seed)
                    torch.cuda.manual_seed(seed)
                    with torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=config.precision == "bf16"
                    ):
                        metrics = model(batch, evaluation_steps=config.eval_steps)
                    for key, value in metrics.items():
                        if key not in totals:
                            totals[key] = torch.zeros_like(value, dtype=torch.float64)
                        if index < len(clips):
                            totals[key] += value
                # A rank's eligible sample can have zero valid scene points. Keep
                # the same reduction keys across ranks even in this case.
                if config.stage == "flow" and any(
                    d.scene_flow and d.domain == domain for d in config.datasets
                ):
                    for suffix in ("mean", "final"):
                        totals.setdefault(
                            f"scene_flow_m_{suffix}",
                            torch.zeros(2, device=device, dtype=torch.float64),
                        )
                for key, value in sorted(totals.items()):
                    if world > 1:
                        dist.all_reduce(value)
                    total, count = value.tolist()
                    if count:
                        if not torch.isfinite(value).all():
                            raise FloatingPointError(f"Non-finite validation metric {domain}/{key}")
                        results[f"{domain}/{key}"] = total / count
                results[f"{domain}/clips"] = len(clips)
    finally:
        model.train(was_training)
    return results
