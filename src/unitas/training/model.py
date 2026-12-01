"""Training forward pass over the shared UNITAS model."""

from __future__ import annotations

import torch

from unitas.models.model import UnitasModel

from .loss import compute_loss
from .targets import sanitize_trajectory_supervision
from .metrics import prediction_metrics


class TrainingModel(UnitasModel):
    def configure_decoder_attention(self, backend, precision):
        self.decoder_attention = self.decoder.configure_attention(backend, bf16=precision == "bf16")

    def configure_training(
        self, *, stage="flow", vision_checkpointing=True, language_checkpointing=True
    ):
        if stage not in {"codec", "flow"}:
            raise ValueError("stage must be codec or flow")
        if self.config.use_frustum_pe_routing:
            raise ValueError(
                "These simulation training recipes use depth PE without frustum routing."
            )
        self.config.train_stage = stage
        self.requires_grad_(stage == "flow")
        self.decoder.flow_chunk_codec.requires_grad_(stage == "codec")
        self.train()
        if stage == "flow":
            self.florence_model.vision_tower.enable_checkpoint = vision_checkpointing
            if language_checkpointing:
                self.florence_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            else:
                self.florence_model.gradient_checkpointing_disable()
        else:
            self.florence_model.eval()

    def _vlm_grad_enabled(self):
        return self.config.train_stage == "flow" and self.training and torch.is_grad_enabled()

    def forward(self, batch, *, evaluation_steps=None):
        batch = sanitize_trajectory_supervision(batch)
        if evaluation_steps is not None and self.config.train_stage == "flow":
            inputs = self.sampling_inputs(batch)
            if batch["scene_flows"].shape[2]:
                inputs.update(
                    decode_target="both",
                    scene_xyz0=batch["scene_flows"][:, 0],
                    scene_mask=batch["scene_supervised_mask"][:, 0].bool(),
                    scene_flow_fps=batch["scene_flow_fps"],
                    scene_flow_horizon=batch["scene_flow_horizon"],
                    scene_steps=evaluation_steps,
                )
            condition = self.encode_batch(batch).decoder_kwargs()
            pred = self.decoder.sample(
                **condition, **inputs, steps=evaluation_steps, mot_action_steps=evaluation_steps
            )
            return prediction_metrics(pred, batch)

        device = batch["robot_flows"].device
        history_mask = batch["history_robot_exists"].bool()
        eef_history_mask = batch["history_eef_exists"].bool()
        trajectories = {
            "gripper_flows": batch["robot_flows"],
            "gripper_mask": batch["robot_exists"].bool(),
            "history_gripper_flows": self._replace_invalid_history_with_current(
                batch["history_robot_flows"], history_mask
            ),
            "history_gripper_mask": history_mask,
            "eef_flows": self._pack_eef_flows(batch["eef_poses"], batch["eef_open"]),
            "eef_mask": batch["eef_exists"].bool(),
            "history_eef_flows": self._pack_eef_flows(
                self._replace_invalid_history_with_current(
                    batch["history_eef_poses"], eef_history_mask
                ),
                self._replace_invalid_history_with_current(
                    batch["history_eef_open"], eef_history_mask
                ),
            ),
            "history_eef_mask": eef_history_mask,
        }
        for key in ("gripper_flow_fps", "gripper_flow_horizon", "eef_flow_fps", "eef_flow_horizon"):
            trajectories[key] = batch[key]
        for key in ("robot_codec_exists", "history_robot_codec_exists"):
            if key in batch:
                name = key.replace("robot_codec_exists", "gripper_codec_mask")
                trajectories[name] = batch[key].bool()
        scene = batch["scene_flows"].shape[2] > 0
        if scene:
            mask = batch["scene_exists"] & batch["scene_supervised_mask"]
            mask = mask & batch["scene_supervised_mask"][:, :1]
            trajectories.update(
                scene_flows=batch["scene_flows"],
                scene_flow_mask=mask,
                scene_flow_fps=batch["scene_flow_fps"],
                scene_flow_horizon=batch["scene_flow_horizon"],
            )
        if self.config.train_stage == "codec":
            # The codec consumes trajectories only; Florence is never evaluated.
            b = len(batch["robot_flows"])
            condition = {
                "vlm_tokens": torch.zeros(b, 0, self.config.vlm_dim, device=device),
                "aux_visual_tokens": None,
                "vlm_mask": torch.zeros(b, 0, dtype=torch.bool, device=device),
                "aux_visual_mask": None,
                "vlm_xyz": torch.zeros(b, 0, 3, device=device),
                "aux_visual_xyz": None,
                "vlm_xyz_mask": torch.zeros(b, 0, dtype=torch.bool, device=device),
                "aux_visual_xyz_mask": None,
            }
        else:
            condition = self.encode_batch(batch).decoder_kwargs()
        losses = compute_loss(self.decoder, **condition, **trajectories, enable_scene_flow_loss=scene)
        if evaluation_steps is not None:
            return {key: torch.stack((value, value.new_ones(()))) for key, value in losses.items()}
        return losses
