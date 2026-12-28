"""Model initialization and resumable training checkpoints."""

from __future__ import annotations

import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullOptimStateDictConfig,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
)

from .config import DatasetConfig, ModelConfig


def load_weights(model, saved):
    state = saved["model"]
    # Florence's language decoder is not used to encode observations.
    generation = (
        "florence_model.language_model.model.decoder.",
        "florence_model.language_model.lm_head.",
        "florence_model.language_model.final_logits_bias",
    )
    state = {key.removeprefix("module."): value for key, value in state.items()}
    state = {key: value for key, value in state.items() if not key.startswith(generation)}
    model.load_state_dict(state, strict=True)


def load_codec(model, path):
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state = saved.get("model", saved.get("decoder", saved))
    codec = saved.get("flow_chunk_codec", saved.get("codec"))
    if codec is None:
        for prefix in ("decoder.flow_chunk_codec.", "flow_chunk_codec."):
            codec = {
                key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)
            }
            if codec:
                break
    if not codec:
        raise ValueError("Checkpoint does not contain the flow codec")
    model.decoder.flow_chunk_codec.load_state_dict(codec, strict=True)
    for name in ("latent_ema_mean", "latent_ema_std"):
        value = state.get(f"decoder.{name}", state.get(name, saved.get(name)))
        if value is None:
            raise ValueError(f"Codec checkpoint is missing {name}")
        target = getattr(model.decoder, name)
        if not isinstance(value, torch.Tensor) or value.shape != target.shape:
            raise ValueError(f"Expected {name} with shape {tuple(target.shape)}")
        if not torch.isfinite(value).all() or (name.endswith("std") and not (value > 0).all()):
            raise ValueError(f"Invalid codec statistics: {name}")
        target.copy_(value)


def capture_rng():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def full_state(model):
    if isinstance(model, FSDP):
        return FSDP.state_dict_type(
            model,
            StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True),
        )
    return nullcontext()


def save_checkpoint(model, raw_model, optimizer, config, step, output, data_fingerprint):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    states = [None] * world
    rng = capture_rng()
    if world > 1:
        dist.all_gather_object(states, rng)
    else:
        states[0] = rng
    with full_state(model):
        weights = model.state_dict() if isinstance(model, FSDP) else raw_model.state_dict()
        optim = (
            FSDP.optim_state_dict(model, optimizer)
            if isinstance(model, FSDP)
            else optimizer.state_dict()
        )
    if rank == 0:
        output = Path(output)
        path = output / f"checkpoint-{step:06d}.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save(
            dict(
                model=weights,
                args=vars(raw_model.args),
                optimizer=optim,
                step=step,
                config=asdict(config),
                rng=states,
                format="unitas-training-v2",
                data_fingerprint=data_fingerprint,
                attention=raw_model.florence_encoder.attn_implementation,
                decoder_attention=raw_model.decoder_attention,
            ),
            temporary,
        )
        os.replace(temporary, path)
        print(f"Saved {path}", flush=True)
    if world > 1:
        dist.barrier()


def validate_resume(saved, config, world_size, data_fingerprint):
    if saved.get("format") != "unitas-training-v2" or "optimizer" not in saved:
        raise ValueError(
            "--resume needs a training checkpoint from this code; use --init for model weights."
        )
    if len(saved["rng"]) != world_size:
        raise ValueError(
            "Resume with the original world size, or use --init to start a new optimizer."
        )
    current = asdict(config)
    if saved["data_fingerprint"] != data_fingerprint:
        raise ValueError("Episode catalog or split changed since this checkpoint")
    ignored = {"max_steps", "log_every", "save_every", "eval_every", "eval_samples", "eval_steps", "wandb"}
    rates = ("decoder_lr", "florence_lr")
    previous = {"split_version": 1, **saved["config"]}
    # Older depth-only checkpoints predate the optional routing and depth-view fields.
    previous["model"] = asdict(ModelConfig(**previous["model"]))
    previous["datasets"] = [asdict(DatasetConfig(**d)) for d in previous["datasets"]]
    changed = [
        key for key in current
        if key not in ignored and key not in rates and current[key] != previous.get(key)
    ]
    if changed:
        raise ValueError(f"Resume configuration changed: {changed}. Use --init for a new run.")
    if config.max_steps <= saved["step"]:
        raise ValueError("max_steps must exceed the checkpoint step")
    for key in rates:
        if current[key] > saved["config"][key]:
            raise ValueError(f"Resume can keep or lower {key}")


def restore_optimizer(model, optimizer, state, config):
    if isinstance(model, FSDP):
        state = FSDP.optim_state_dict_to_load(model, optimizer, state)
    optimizer.load_state_dict(state)
    rates = {"decoder": config.decoder_lr, "florence": config.florence_lr}
    for group in optimizer.param_groups:
        # Optimizer loading restores the old group rates as well as the moments.
        group["lr"] = group["initial_lr"] = rates[group["name"]]
