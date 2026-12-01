"""Train the trajectory codec or the UNITAS flow model."""

from __future__ import annotations

import argparse
import json
import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .checkpoint import (
    load_codec,
    load_weights,
    restore_optimizer,
    restore_rng,
    validate_resume,
)
from .config import TrainConfig
from .data.collate import custom_collate_fn
from .data.stream import EpisodeStream
from .engine import train_loop
from .model import TrainingModel
from .reporting import start_wandb
from .validation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--florence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    initialize = parser.add_mutually_exclusive_group()
    initialize.add_argument(
        "--codec", type=Path,
        help="Load the trajectory codec and latent statistics from a standalone codec or UNITAS checkpoint",
    )
    initialize.add_argument(
        "--init", type=Path, help="Initialize model weights with a fresh optimizer"
    )
    initialize.add_argument(
        "--resume", type=Path, help="Resume weights, optimizer, RNG and data position"
    )
    parser.add_argument(
        "--evaluate", choices=["val", "test"], help="Evaluate --init on reserved episodes"
    )
    options = parser.parse_args()
    config = TrainConfig.load(options.config)
    if options.evaluate and not options.init:
        parser.error("--evaluate requires --init")
    if config.stage == "flow" and not (options.codec or options.init or options.resume):
        parser.error("Flow training needs --codec, --init or --resume")
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA/ROCm device")
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        run(options, config, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(options, config, device, rank, world):
    output = options.output
    error = [None]
    if rank == 0:
        try:
            if output.exists() and any(output.iterdir()):
                if not options.resume or options.resume.parent.resolve() != output.resolve():
                    raise FileExistsError(f"Choose an empty output directory: {output}")
                latest = max(output.glob("checkpoint-*.pt"), default=None)
                if latest is not None and latest.resolve() != options.resume.resolve():
                    raise FileExistsError(
                        "Use a new output directory to resume an older checkpoint"
                    )
            output.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            error[0] = str(exc)
    if world > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise OSError(error[0])
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    initial = options.resume or options.init
    saved = torch.load(initial, map_location="cpu", weights_only=False, mmap=True) if initial else None
    if (options.resume or options.evaluate) and saved and saved.get("format") == "unitas-training-v2":
        config.split_version = saved["config"].get("split_version", 1)
    args = config.model_args(options.florence_dir.resolve())
    dataset = EpisodeStream(config, rank=rank, world_size=world, split=options.evaluate or "train")
    validation = (
        EpisodeStream(config, split="val") if config.eval_every and not options.evaluate else None
    )
    if validation is not None and not validation.counts["val"]:
        raise ValueError(
            "Validation requires at least three episodes in a domain, or set eval_every: 0"
        )
    if options.evaluate and not dataset.counts[options.evaluate]:
        raise ValueError(f"No episodes in the {options.evaluate} split")
    raw_model = TrainingModel(args, device=device)
    raw_model.to(device)
    raw_model.configure_decoder_attention(config.decoder_attention, config.precision)
    if (
        config.attention == "flash_attention_2"
        and raw_model.florence_encoder.attn_implementation != config.attention
    ):
        raise RuntimeError("FlashAttention 2 was requested for Florence but is unavailable")
    if saved is not None:
        if options.resume:
            validate_resume(saved, config, world, dataset.fingerprint)
            if saved["attention"] != raw_model.florence_encoder.attn_implementation:
                raise ValueError("Resume requires the same resolved Florence attention backend")
            if saved["decoder_attention"] != raw_model.decoder_attention:
                raise ValueError("Resume requires the same resolved decoder attention backend")
        load_weights(raw_model, saved)
    elif options.codec:
        load_codec(raw_model, options.codec)
    raw_model.configure_training(
        stage=config.stage,
        vision_checkpointing=config.vision_checkpointing,
        language_checkpointing=config.language_checkpointing,
    )
    model = raw_model
    if world > 1:
        if config.strategy == "fsdp":
            model = FSDP(
                raw_model,
                device_id=device,
                use_orig_params=True,
                sync_module_states=True,
                sharding_strategy=ShardingStrategy[config.fsdp_sharding_strategy.upper()],
            )
        else:
            model = DDP(raw_model, device_ids=[device.index], find_unused_parameters=True)
    if options.evaluate:
        metrics = evaluate(model, dataset, config, args, device, rank, world)
        if rank == 0:
            record = {"split": options.evaluate, **metrics}
            (output / "evaluation.json").write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps(record), flush=True)
        return

    groups = []
    for name, module, lr in (
        ("decoder", raw_model.decoder, config.decoder_lr),
        ("florence", raw_model.florence_model, config.florence_lr),
    ):
        params = [p for p in module.parameters() if p.requires_grad]
        if params:
            groups.append(dict(params=params, lr=lr, initial_lr=lr, name=name))
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    step = 0
    if options.resume:
        restore_optimizer(model, optimizer, saved["optimizer"], config)
        step = int(saved["step"])
    dataset.start_batch = step * config.gradient_accumulation
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        collate_fn=partial(custom_collate_fn, args=args),
        pin_memory=True,
        multiprocessing_context="spawn" if config.num_workers else None,
        generator=torch.Generator().manual_seed(config.seed + rank),
    )
    iterator = iter(loader)
    if options.resume:
        restore_rng(saved["rng"][rank])
    else:
        # Same initial weights on all ranks; independent training noise thereafter.
        torch.manual_seed(config.seed + rank)
    del saved
    if rank == 0:
        (output / "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False))
        (output / "runtime.json").write_text(
            json.dumps(
                dict(
                    torch=torch.__version__,
                    world_size=world,
                    attention=raw_model.florence_encoder.attn_implementation,
                    decoder_attention=raw_model.decoder_attention,
                    global_batch=config.batch_size * config.gradient_accumulation * world,
                    split_counts=dataset.counts,
                    data_fingerprint=dataset.fingerprint,
                ),
                indent=2,
            )
        )
    logger = start_wandb(
        config,
        output,
        resume=options.resume is not None,
        split_counts=dataset.counts,
        rank=rank,
        world=world,
    )
    with logger if logger is not None else nullcontext():
        train_loop(
            model,
            raw_model,
            optimizer,
            iterator,
            config,
            validation=validation,
            data_fingerprint=dataset.fingerprint,
            output=output,
            device=device,
            rank=rank,
            world=world,
            step=step,
            logger=logger,
        )


if __name__ == "__main__":
    main()
