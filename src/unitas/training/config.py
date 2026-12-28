"""Training configuration, read from a plain YAML file."""

from __future__ import annotations

import math
from argparse import Namespace
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .data.readers import READERS


@dataclass
class DatasetConfig:
    domain: str
    root: str
    horizon: int
    fps: float
    weight: float = 1.0
    depth_views: list[int] | None = None
    scene_flow: bool = False
    scene_drop_rate: float = 0.99
    grid_size: float = 0.005
    max_scene_points: int = 12000

    def __post_init__(self):
        if self.domain not in READERS:
            raise ValueError(f"Unsupported dataset: {self.domain}")
        if self.depth_views is not None and (
            not isinstance(self.depth_views, list)
            or any(type(i) is not int or i not in (0, 1, 2) for i in self.depth_views)
        ):
            raise ValueError("depth_views must contain camera indices 0, 1 or 2")
        if not self.root or self.horizon <= 0 or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Datasets require a root and positive horizon/fps")
        if not math.isfinite(self.weight) or self.weight <= 0 or not 0 <= self.scene_drop_rate < 1:
            raise ValueError("Invalid dataset weight or scene_drop_rate")
        if self.max_scene_points <= 0 or not math.isfinite(self.grid_size) or self.grid_size <= 0:
            raise ValueError("max_scene_points and grid_size must be positive")


@dataclass
class ModelConfig:
    hidden_size: int = 1280
    depth: int = 28
    num_heads: int = 20
    codec_dim: int = 256
    num_gripper_tokens: int = 20
    vlm_dim: int = 1024
    vlm_image_size: int = 224
    vlm_num_image_tokens: int = 50
    visual_pos_merge_size: int = 32
    position_encoding: str = "additive"
    use_frustum_pe_routing: bool = False
    frustum_pe_distill_weight: float = 0.1
    frustum_pe_route_force_prob: float = 0.1
    frustum_pe_route_force_warmup_epochs: float = 0.0
    max_prediction_time: float = 3.0
    time_dim: int = 32
    mlp_ratio: float = 4.0

    def __post_init__(self):
        if not isinstance(self.use_frustum_pe_routing, bool):
            raise ValueError("use_frustum_pe_routing must be a boolean")
        if self.use_frustum_pe_routing and self.position_encoding not in {
            "additive",
            "additive_rope4d",
        }:
            raise ValueError("Frustum routing requires additive position encoding")
        if not 0 <= self.frustum_pe_route_force_prob <= 1:
            raise ValueError("frustum_pe_route_force_prob must be in [0, 1]")
        for key in ("frustum_pe_distill_weight", "frustum_pe_route_force_warmup_epochs"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")


@dataclass
class WandbConfig:
    project: str | None = None
    entity: str | None = None
    name: str | None = None
    mode: str = "online"

    def __post_init__(self):
        if self.mode not in {"online", "offline", "disabled"}:
            raise ValueError("wandb.mode must be online, offline or disabled")


@dataclass
class TrainConfig:
    datasets: list[DatasetConfig]
    model: ModelConfig = field(default_factory=ModelConfig)
    stage: str = "flow"
    batch_size: int = 32
    gradient_accumulation: int = 1
    num_workers: int = 4
    max_steps: int = 100000
    decoder_lr: float = 1e-4
    florence_lr: float = 1e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.001
    grad_clip: float = 5.0
    seed: int = 160484
    save_every: int = 2500
    log_every: int = 10
    eval_every: int = 5000
    eval_samples: int = 32
    eval_steps: int = 10
    split_version: int = 2
    split_seed: int = 160484
    wandb: WandbConfig = field(default_factory=WandbConfig)
    strategy: str = "ddp"
    fsdp_sharding_strategy: str = "full_shard"
    precision: str = "bf16"
    attention: str = "auto"
    decoder_attention: str = "sdpa"
    vision_checkpointing: bool = True
    language_checkpointing: bool = False

    def __post_init__(self):
        if self.split_version not in (1, 2):
            raise ValueError("split_version must be 1 or 2")
        if not self.datasets:
            raise ValueError("At least one dataset is required")
        if self.stage not in {"flow", "codec"} or self.strategy not in {"ddp", "fsdp"}:
            raise ValueError("stage must be flow/codec; strategy must be ddp/fsdp")
        if self.fsdp_sharding_strategy not in {"full_shard", "shard_grad_op"}:
            raise ValueError("fsdp_sharding_strategy must be full_shard or shard_grad_op")
        backends = {"auto", "sdpa", "flash_attention_2"}
        if (
            self.precision not in {"bf16", "fp32"}
            or self.attention not in backends
            or self.decoder_attention not in backends
        ):
            raise ValueError("Unsupported precision/attention")
        if self.precision == "fp32" and "flash_attention_2" in (
            self.attention,
            self.decoder_attention,
        ):
            raise ValueError("FlashAttention 2 requires mixed precision; use SDPA for FP32")
        for key in (
            "batch_size",
            "gradient_accumulation",
            "max_steps",
            "save_every",
            "log_every",
            "eval_samples",
            "eval_steps",
        ):
            if int(getattr(self, key)) <= 0:
                raise ValueError(f"{key} must be positive")
        if min(self.num_workers, self.warmup_steps, self.eval_every) < 0:
            raise ValueError("num_workers, warmup_steps and eval_every must be nonnegative")
        for key in ("decoder_lr", "florence_lr", "grad_clip"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive and finite")
        domains = {}
        for data in self.datasets:
            if data.horizon / data.fps > self.model.max_prediction_time:
                raise ValueError(f"{data.domain} trajectory exceeds max_prediction_time")
            spec = (data.horizon, data.fps)
            if data.domain in domains and domains[data.domain] != spec:
                raise ValueError("Sources from one domain must share horizon/fps")
            domains[data.domain] = spec

    @classmethod
    def load(cls, path):
        with Path(path).open() as stream:
            values = yaml.safe_load(stream)
        values["datasets"] = [DatasetConfig(**item) for item in values["datasets"]]
        values["model"] = ModelConfig(**values.get("model", {}))
        values["wandb"] = WandbConfig(**values.get("wandb", {}))
        return cls(**values)

    def model_args(self, florence_dir):
        values = {f"action_flow_{key}": value for key, value in asdict(self.model).items()}
        values.update(
            action_flow_attn_type="mot",
            action_flow_camera="cam0",
            action_flow_vlm_backend="florence2",
            action_flow_context_conditioning="zero_vector",
            action_flow_mot_state_conditioning="zero_vector",
            disable_center_shift=True,
            robotwin_coordinate_frame="bimanual_midpoint",
            florence_model_name=str(florence_dir),
            florence_local_files_only=True,
            florence_dtype="fp32",
            florence_attn_implementation="sdpa" if self.precision == "fp32" else self.attention,
        )
        # Saved checkpoints carry one temporal specification per domain.
        for data in self.datasets:
            for key, value in {
                "prediction_horizon": data.horizon,
                "history_horizon": data.horizon,
                "scene_flow_horizon": data.horizon,
                "gripper_flow_fps": data.fps,
                "scene_flow_fps": data.fps,
            }.items():
                values[f"{data.domain}_action_flow_{key}"] = value
        return Namespace(**values)
