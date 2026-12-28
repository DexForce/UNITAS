"""Codec reconstruction and rectified-flow objectives.

Gripper and direct-action experts share t = 1 - Beta(1.5, 1). Scene flow
uses an independent time and the clean gripper latent as its condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass
class GripperTokenBatch:
    """Fixed-size gripper point set and clean relative flow target."""

    xyz0: torch.Tensor
    clean_relative_flow: torch.Tensor
    history_relative_flow: torch.Tensor
    token_mask: torch.Tensor
    gripper_mask: torch.Tensor
    fps: torch.Tensor
    horizon: torch.Tensor


@dataclass
class EEFTokenBatch:
    """Split per-arm EEF trajectories and their absolute frame-0 anchors."""

    xyz0: torch.Tensor
    rotgrip0: torch.Tensor
    clean_xyz_relative_flow: torch.Tensor
    clean_rotgrip_relative_flow: torch.Tensor
    history_xyz_relative_flow: torch.Tensor
    history_rotgrip_relative_flow: torch.Tensor
    token_mask: torch.Tensor
    eef_mask: torch.Tensor
    fps: torch.Tensor
    horizon: torch.Tensor


@dataclass
class SceneFlowTokenBatch:
    xyz0: torch.Tensor
    clean_relative_flow: torch.Tensor
    token_mask: torch.Tensor
    scene_flow_mask: torch.Tensor
    fps: torch.Tensor
    horizon: torch.Tensor


def _latent_vector_field_mse(decoder, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE over latent dims per token for flow-matching vector fields."""
    return (pred - target).pow(2).mean(dim=-1)


def _masked_latent_channel_stats_from_pairs(
    decoder, latent_mask_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean/std pooled over all valid tokens from one or more latent branches."""
    ref_latent = latent_mask_pairs[0][0]
    sum_x = None
    token_count = ref_latent.new_zeros(())
    for latent, mask in latent_mask_pairs:
        valid = mask.to(device=latent.device, dtype=torch.bool).unsqueeze(-1)
        masked = torch.where(valid, latent, torch.zeros_like(latent))
        branch_sum = masked.sum(dim=(0, 1))
        sum_x = branch_sum if sum_x is None else sum_x + branch_sum
        token_count = token_count + valid.sum().to(dtype=latent.dtype)
    token_count = token_count.clamp(min=1.0)
    mean = sum_x / token_count
    sum_sq = None
    for latent, mask in latent_mask_pairs:
        valid = mask.to(device=latent.device, dtype=torch.bool).unsqueeze(-1)
        centered = torch.where(valid, latent - mean.view(1, 1, -1), torch.zeros_like(latent))
        branch_sq = centered.pow(2).sum(dim=(0, 1))
        sum_sq = branch_sq if sum_sq is None else sum_sq + branch_sq
    std = (sum_sq / token_count).sqrt().clamp(min=1e-05)
    return (mean, std)


def _update_latent_ema(
    decoder,
    latent_mask_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ema_mean: torch.Tensor,
    ema_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update running per-channel latent mean/std EMA (no loss).

    Used only to track codec latent statistics so flow-matching can consume
    standardized features ``(z - ema_mean) / ema_std``. Buffers are
    checkpointed and reused at sampling time.
    Returns ``(ema_std_mean, batch_std_mean)`` for logging.

    Stage-2 (``train_stage=flow``): codecs are frozen and EMA is loaded from
    the stage-1 checkpoint — do not keep updating the buffers.
    """
    with torch.no_grad():
        train_stage = decoder.config.train_stage
        if train_stage == "flow":
            _, batch_std = _masked_latent_channel_stats_from_pairs(decoder, latent_mask_pairs)
            return (ema_std.mean().detach(), batch_std.mean().detach())
        batch_mean, batch_std = _masked_latent_channel_stats_from_pairs(decoder, latent_mask_pairs)
        if decoder.training:
            momentum = float(decoder.config.latent_ema_momentum)
            candidate_mean = ema_mean * momentum + batch_mean * (1.0 - momentum)
            candidate_std = ema_std * momentum + batch_std * (1.0 - momentum)
            commit = (
                torch.isfinite(batch_mean).all()
                & torch.isfinite(batch_std).all()
                & torch.isfinite(candidate_mean).all()
                & torch.isfinite(candidate_std).all()
            )
            ema_mean.copy_(torch.where(commit, candidate_mean, ema_mean))
            ema_std.copy_(torch.where(commit, candidate_std, ema_std))
        return (ema_std.mean().detach(), batch_std.mean().detach())


def prepare_eef_tokens(
    decoder,
    history_eef_flows: torch.Tensor,
    eef_flows: torch.Tensor,
    eef_mask: torch.Tensor,
    eef_flow_fps: torch.Tensor,
    eef_flow_horizon: torch.Tensor,
) -> EEFTokenBatch:
    xyz, rotgrip = (eef_flows[:, :, :, :3], eef_flows[:, :, :, 3:])
    history_xyz, history_rotgrip = (history_eef_flows[:, :, :, :3], history_eef_flows[:, :, :, 3:])
    xyz0 = xyz[:, 0]
    rot0 = rotgrip[:, 0, :, :-1]
    grip0 = rotgrip[:, 0, :, -1:].clamp(0.0, 1.0)
    rotgrip0 = torch.cat([rot0, grip0], dim=-1)
    clean_xyz_relative_flow = xyz[:, 1:, ...] - xyz0[:, None, ...]
    history_xyz_relative_flow = xyz0[:, None, ...] - history_xyz[:, :-1, ...]
    clean_rot_relative_flow = decoder._eef_rot_to_relative_chunks(rotgrip[:, 1:, :, :-1], rot0)
    history_rot_relative_flow = decoder._eef_rot_to_relative_chunks(
        history_rotgrip[:, :-1, :, :-1], rot0
    )
    clean_grip = rotgrip[:, 1:, :, -1:].clamp(0.0, 1.0)
    history_grip = history_rotgrip[:, :-1, :, -1:].clamp(0.0, 1.0)
    clean_rotgrip_relative_flow = torch.cat([clean_rot_relative_flow, clean_grip], dim=-1)
    history_rotgrip_relative_flow = torch.cat([history_rot_relative_flow, history_grip], dim=-1)
    token_mask = eef_mask[:, 0, :]
    finite = (
        torch.isfinite(clean_xyz_relative_flow).all(dim=(1, 3))
        & torch.isfinite(history_xyz_relative_flow).all(dim=(1, 3))
        & torch.isfinite(clean_rotgrip_relative_flow).all(dim=(1, 3))
        & torch.isfinite(history_rotgrip_relative_flow).all(dim=(1, 3))
        & torch.isfinite(xyz0).all(dim=-1)
        & torch.isfinite(rot0).all(dim=-1)
        & torch.isfinite(grip0).all(dim=-1)
    )
    token_mask = token_mask & finite
    T = eef_mask.shape[1]
    eef_mask[
        torch.arange(T, device=eef_mask.device)[None, :]
        > eef_flow_horizon.to(device=eef_mask.device)[:, None]
    ] = False
    eef_mask = eef_mask * token_mask[:, None, :]
    eef_mask = eef_mask[:, 1:]
    return EEFTokenBatch(
        xyz0=torch.nan_to_num(xyz0),
        rotgrip0=torch.nan_to_num(rotgrip0),
        clean_xyz_relative_flow=torch.nan_to_num(clean_xyz_relative_flow),
        clean_rotgrip_relative_flow=torch.nan_to_num(clean_rotgrip_relative_flow),
        history_xyz_relative_flow=torch.nan_to_num(history_xyz_relative_flow),
        history_rotgrip_relative_flow=torch.nan_to_num(history_rotgrip_relative_flow),
        token_mask=token_mask,
        eef_mask=eef_mask,
        fps=eef_flow_fps,
        horizon=eef_flow_horizon,
    )


def _pack_mot_action(decoder, eef: EEFTokenBatch) -> torch.Tensor:
    """Pack future bimanual EEF fields into H direct-action tokens."""
    xyz = eef.clean_xyz_relative_flow * float(decoder.config.mot_xyz_scale)
    rotation = eef.clean_rotgrip_relative_flow[..., :6] * float(decoder.config.mot_rotation_scale)
    gripper = eef.clean_rotgrip_relative_flow[..., 6:7] * float(decoder.config.mot_gripper_scale)
    per_arm = torch.cat([xyz, rotation, gripper], dim=-1)
    return per_arm.flatten(start_dim=2)


def prepare_scene_flow_tokens(
    decoder,
    scene_flows: torch.Tensor,
    scene_flow_mask: torch.Tensor,
    scene_flow_fps: torch.Tensor,
    scene_flow_horizon: torch.Tensor,
) -> SceneFlowTokenBatch:
    B, T, Ns, _ = scene_flows.shape
    device = scene_flows.device
    flow_dtype = scene_flows.dtype
    scene_flow_mask = scene_flow_mask.to(device=device, dtype=torch.bool)
    token_mask = scene_flow_mask[:, 0, ...]
    scene_flows = scene_flows * token_mask.unsqueeze(1).unsqueeze(-1).to(dtype=flow_dtype)
    scene_flow_mask = scene_flow_mask & token_mask[:, None, :]
    scene_flow_mask[torch.arange(T, device=device)[None, :] > scene_flow_horizon[:, None]] = False
    scene_flow_mask = scene_flow_mask[:, 1:]
    xyz0 = scene_flows[:, 0, ...]
    clean_relative_flow = scene_flows[:, 1:, ...] - xyz0[:, None]
    return SceneFlowTokenBatch(
        xyz0=xyz0,
        clean_relative_flow=clean_relative_flow,
        token_mask=token_mask,
        scene_flow_mask=scene_flow_mask,
        fps=scene_flow_fps,
        horizon=scene_flow_horizon,
    )


def _xyz_reconstruction_loss(
    decoder, reconstructed: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Masked point MSE that is finite even when invalid slots are not."""
    valid = mask.to(device=reconstructed.device, dtype=torch.bool)
    safe_reconstructed = torch.where(
        valid.unsqueeze(-1), reconstructed, torch.zeros_like(reconstructed)
    )
    safe_target = torch.where(valid.unsqueeze(-1), target, torch.zeros_like(target))
    error = (safe_reconstructed - safe_target).pow(2).sum(dim=-1)
    return error.sum() / valid.sum().clamp(min=1).to(dtype=error.dtype)


def _gripper_reconstruction_masks(
    decoder,
    gripper: GripperTokenBatch,
    history_supervision_mask: torch.Tensor,
    *,
    train_stage: str,
    future_codec_mask: torch.Tensor | None = None,
    history_codec_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate codec reconstruction validity from Stage-2 supervision."""
    chunk_steps = int(gripper.clean_relative_flow.shape[1])
    device = gripper.gripper_mask.device
    step_ids = torch.arange(chunk_steps, device=device)[None, :, None]
    horizon = gripper.horizon[:, None, None].to(device=device)
    future_horizon_mask = step_ids < horizon
    history_horizon_mask = step_ids >= chunk_steps - horizon
    token_mask = gripper.token_mask[:, None, :]
    if str(train_stage).lower() != "codec":
        return (
            gripper.gripper_mask,
            history_supervision_mask[:, :-1].to(device=device, dtype=torch.bool) & token_mask,
        )
    future = (
        token_mask & future_horizon_mask
        if future_codec_mask is None
        else future_codec_mask[:, 1:].to(device=device, dtype=torch.bool)
        & token_mask
        & future_horizon_mask
    )
    history = (
        token_mask & history_horizon_mask
        if history_codec_mask is None
        else history_codec_mask[:, :-1].to(device=device, dtype=torch.bool)
        & token_mask
        & history_horizon_mask
    )
    return (future, history)


def prepare_gripper_tokens(
    decoder,
    history_gripper_flows: torch.Tensor,
    gripper_flows: torch.Tensor,
    gripper_mask: torch.Tensor,
    gripper_flow_fps: torch.Tensor,
    gripper_flow_horizon: torch.Tensor,
) -> GripperTokenBatch:
    B, T, Ng, _ = gripper_flows.shape
    Th, Nh = history_gripper_flows.shape[1:3]
    assert T == Th and Ng == Nh
    gripper_mask = gripper_mask.to(device=gripper_flows.device, dtype=torch.bool)
    token_mask = gripper_mask[:, 0, ...].clone()
    history_gripper_flows = torch.where(
        token_mask[:, None, :, None], history_gripper_flows, torch.zeros_like(history_gripper_flows)
    )
    gripper_flows = torch.where(
        token_mask[:, None, :, None], gripper_flows, torch.zeros_like(gripper_flows)
    )
    gripper_mask = gripper_mask & token_mask[:, None, :]
    gripper_mask[
        torch.arange(T, device=gripper_mask.device)[None, :]
        > gripper_flow_horizon.to(device=gripper_mask.device)[:, None]
    ] = False
    xyz0 = gripper_flows[:, 0, ...]
    clean_relative_flow = gripper_flows[:, 1:] - xyz0[:, None]
    history_relative_flow = xyz0[:, None] - history_gripper_flows[:, :-1]
    return GripperTokenBatch(
        xyz0=xyz0,
        clean_relative_flow=clean_relative_flow,
        history_relative_flow=history_relative_flow,
        token_mask=token_mask,
        gripper_mask=gripper_mask[:, 1:],
        fps=gripper_flow_fps,
        horizon=gripper_flow_horizon,
    )


def _sample_fm_timestep(
    decoder, batch_size: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Sample FM time ``t = 1 - Beta(alpha, beta)`` in ``[0, 1]``."""
    alpha = float(decoder.config.flow_timestep_beta_alpha)
    beta = float(decoder.config.flow_timestep_beta_beta)
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError(f"flow_timestep_beta_alpha/beta must be > 0, got {alpha}, {beta}")
    concentration1 = torch.full((), alpha, device=device, dtype=torch.float32)
    concentration0 = torch.full((), beta, device=device, dtype=torch.float32)
    dist = torch.distributions.Beta(concentration1, concentration0)
    return (1.0 - dist.sample((batch_size,))).to(dtype=dtype)


def compute_loss(
    decoder,
    vlm_tokens: torch.Tensor,
    aux_visual_tokens: torch.Tensor | None,
    vlm_mask: torch.Tensor,
    aux_visual_mask: torch.Tensor | None,
    history_gripper_flows: torch.Tensor,
    history_eef_flows: torch.Tensor,
    history_gripper_mask: torch.Tensor,
    history_eef_mask: torch.Tensor,
    gripper_flows: torch.Tensor,
    eef_flows: torch.Tensor,
    gripper_mask: torch.Tensor,
    eef_mask: torch.Tensor,
    vlm_xyz: torch.Tensor,
    aux_visual_xyz: torch.Tensor | None,
    vlm_xyz_mask: torch.Tensor,
    aux_visual_xyz_mask: torch.Tensor | None,
    gripper_flow_fps: torch.Tensor,
    eef_flow_fps: torch.Tensor,
    gripper_flow_horizon: torch.Tensor,
    eef_flow_horizon: torch.Tensor,
    scene_flows: torch.Tensor | None = None,
    scene_flow_mask: torch.Tensor | None = None,
    scene_flow_fps: torch.Tensor | None = None,
    scene_flow_horizon: torch.Tensor | None = None,
    vlm_depth_valid_mask: torch.Tensor | None = None,
    aux_visual_depth_valid_mask: torch.Tensor | None = None,
    vlm_intrinsic: torch.Tensor | None = None,
    vlm_extrinsic: torch.Tensor | None = None,
    aux_visual_intrinsic: torch.Tensor | None = None,
    aux_visual_extrinsic: torch.Tensor | None = None,
    vlm_vision_tokens: torch.Tensor | None = None,
    aux_frustum_vision_tokens: torch.Tensor | None = None,
    gripper_codec_mask: torch.Tensor | None = None,
    history_gripper_codec_mask: torch.Tensor | None = None,
    enable_scene_flow_loss: bool = True,
) -> dict[str, torch.Tensor]:
    train_stage = decoder.config.train_stage
    gripper = prepare_gripper_tokens(
        decoder,
        history_gripper_flows=history_gripper_flows,
        gripper_flows=gripper_flows,
        gripper_mask=gripper_mask,
        gripper_flow_fps=gripper_flow_fps,
        gripper_flow_horizon=gripper_flow_horizon,
    )
    eef = (
        None
        if train_stage == "codec"
        else prepare_eef_tokens(
            decoder,
            history_eef_flows=history_eef_flows,
            eef_flows=eef_flows,
            eef_mask=eef_mask,
            eef_flow_fps=eef_flow_fps,
            eef_flow_horizon=eef_flow_horizon,
        )
    )
    if enable_scene_flow_loss and scene_flows is not None:
        assert (
            scene_flow_mask is not None
            and (scene_flow_fps is not None)
            and (scene_flow_horizon is not None)
        )
        scene_flow = prepare_scene_flow_tokens(
            decoder,
            scene_flows=scene_flows,
            scene_flow_mask=scene_flow_mask,
            scene_flow_fps=scene_flow_fps,
            scene_flow_horizon=scene_flow_horizon,
        )
    else:
        scene_flow = None
    _vae_device_type = "cuda" if gripper_flows.is_cuda else gripper_flows.device.type
    with torch.autocast(device_type=_vae_device_type, enabled=False):
        history_gripper_tokens = decoder.flow_chunk_codec.encode(
            gripper.history_relative_flow.float(),
            gripper.fps,
            decoder.config.max_prediction_time,
            gripper.horizon,
            "history",
        )
        gripper_tokens = decoder.flow_chunk_codec.encode(
            gripper.clean_relative_flow.float(),
            gripper.fps,
            decoder.config.max_prediction_time,
            gripper.horizon,
            "future",
        )
        scene_flow_tokens = (
            None
            if scene_flow is None
            else decoder.flow_chunk_codec.encode(
                scene_flow.clean_relative_flow.float(),
                scene_flow.fps,
                decoder.config.max_prediction_time,
                scene_flow.horizon,
                "future",
            )
        )
        latent_ema_pairs = [
            [history_gripper_tokens, gripper.token_mask],
            [gripper_tokens, gripper.token_mask],
        ]
        if scene_flow is not None:
            latent_ema_pairs.append([scene_flow_tokens, scene_flow.token_mask])
        latent_ema_std_mean, latent_batch_std_mean = _update_latent_ema(
            decoder,
            latent_ema_pairs,
            ema_mean=decoder.latent_ema_mean,
            ema_std=decoder.latent_ema_std,
        )
        latent_ema_std_mean.new_zeros(())
        latent_batch_std_mean.new_zeros(())
        recon_history_relative_flow = decoder.flow_chunk_codec.decode(
            history_gripper_tokens,
            gripper.horizon,
            gripper.fps,
            decoder.config.max_prediction_time,
            "history",
        )
        recon_clean_relative_flow = decoder.flow_chunk_codec.decode(
            gripper_tokens,
            gripper.horizon,
            gripper.fps,
            decoder.config.max_prediction_time,
            "future",
        )
        recon_scene_flow_relative_flow = (
            None
            if scene_flow is None
            else decoder.flow_chunk_codec.decode(
                scene_flow_tokens,
                scene_flow.horizon,
                scene_flow.fps,
                decoder.config.max_prediction_time,
                "future",
            )
        )
        gripper_reconstruction_mask, history_gripper_reconstruction_mask = (
            _gripper_reconstruction_masks(
                decoder,
                gripper,
                history_gripper_mask,
                train_stage=train_stage,
                future_codec_mask=gripper_codec_mask,
                history_codec_mask=history_gripper_codec_mask,
            )
        )
        if eef is not None:
            history_eef_mask = history_eef_mask[:, :-1] & eef.token_mask[:, None]
        history_gripper_ae_reconstruction_loss = _xyz_reconstruction_loss(
            decoder,
            recon_history_relative_flow,
            gripper.history_relative_flow.float(),
            history_gripper_reconstruction_mask,
        )
        gripper_ae_reconstruction_loss = _xyz_reconstruction_loss(
            decoder,
            recon_clean_relative_flow,
            gripper.clean_relative_flow.float(),
            gripper_reconstruction_mask,
        )
        scene_flow_ae_reconstruction_loss = gripper_ae_reconstruction_loss.new_zeros(())
        if scene_flow is not None:
            scene_ae_mask = scene_flow.scene_flow_mask.to(dtype=torch.bool)
            scene_flow_ae_reconstruction_loss = _xyz_reconstruction_loss(
                decoder,
                recon_scene_flow_relative_flow,
                scene_flow.clean_relative_flow.float(),
                scene_ae_mask,
            )
        reconstruction_loss = (
            history_gripper_ae_reconstruction_loss + gripper_ae_reconstruction_loss
        ) / 2.0 + scene_flow_ae_reconstruction_loss
        reconstruction_loss = reconstruction_loss * float(
            decoder.config.latent_reconstruction_weight
        )
        if train_stage == "codec":
            zero = reconstruction_loss.new_zeros(())
            return {
                "loss": reconstruction_loss,
                "gripper_loss": zero,
                "scene_loss": zero,
                "ae_reconstruction_loss": reconstruction_loss.detach(),
                "gripper_ae_reconstruction_loss": gripper_ae_reconstruction_loss.detach(),
                "scene_ae_reconstruction_loss": scene_flow_ae_reconstruction_loss.detach(),
                "history_ae_reconstruction_loss": history_gripper_ae_reconstruction_loss.detach(),
                "latent_ema_std_mean": latent_ema_std_mean.detach(),
                "latent_batch_std_mean": latent_batch_std_mean.detach(),
            }
    history_gripper_tokens_fm = decoder._rescale_latent_with_ema(
        history_gripper_tokens.detach(), decoder.latent_ema_mean, decoder.latent_ema_std
    )
    gripper_tokens_fm = decoder._rescale_latent_with_ema(
        gripper_tokens.detach(), decoder.latent_ema_mean, decoder.latent_ema_std
    )
    scene_flow_tokens_fm = (
        None
        if scene_flow is None
        else decoder._rescale_latent_with_ema(
            scene_flow_tokens.detach(), decoder.latent_ema_mean, decoder.latent_ema_std
        )
    )
    B = int(gripper_flows.shape[0])
    device = gripper_flows.device
    dtype = gripper_flows.dtype
    gripper_timestep = _sample_fm_timestep(decoder, B, device, dtype)
    scene_timestep = None if scene_flow is None else _sample_fm_timestep(decoder, B, device, dtype)
    action_timestep = gripper_timestep
    gripper_t = gripper_timestep[:, None, None]
    scene_t = None if scene_timestep is None else scene_timestep[:, None, None]
    gripper_xT_noise = torch.randn_like(gripper_tokens_fm)
    scene_flow_xT_noise = None if scene_flow is None else torch.randn_like(scene_flow_tokens_fm)
    gripper_xt = (1.0 - gripper_t) * gripper_xT_noise + gripper_t * gripper_tokens_fm
    scene_flow_xt = (
        None
        if scene_flow is None
        else (1.0 - scene_t) * scene_flow_xT_noise + scene_t * scene_flow_tokens_fm
    )
    target_gripper_vector_field = gripper_tokens_fm - gripper_xT_noise
    target_scene_flow_vector_field = (
        None if scene_flow is None else scene_flow_tokens_fm - scene_flow_xT_noise
    )
    clean_action = _pack_mot_action(decoder, eef).to(dtype=gripper_xt.dtype)
    action_noise = torch.randn_like(clean_action)
    action_t = action_timestep[:, None, None]
    mot_action_xt = (1.0 - action_t) * action_noise + action_t * clean_action
    mot_action_target = clean_action - action_noise
    # Collect one normalized loss per view, scoped to this forward pass.
    pe_weight = decoder.config.frustum_pe_distill_weight
    distill = decoder.training and decoder.config.use_frustum_pe_routing and pe_weight > 0
    pe_losses = [] if distill else None
    main_out = decoder(
        vlm_tokens=vlm_tokens,
        aux_visual_tokens=aux_visual_tokens,
        vlm_mask=vlm_mask,
        aux_visual_mask=aux_visual_mask,
        history_gripper_tokens=history_gripper_tokens_fm,
        history_gripper_mask=gripper.token_mask,
        gripper_xt=gripper_xt,
        gripper_mask=gripper.token_mask,
        vlm_xyz=vlm_xyz,
        aux_visual_xyz=aux_visual_xyz,
        gripper_xyz0=gripper.xyz0,
        vlm_xyz_mask=vlm_xyz_mask,
        aux_visual_xyz_mask=aux_visual_xyz_mask,
        gripper_xyz0_mask=gripper.token_mask,
        vlm_depth_valid_mask=vlm_depth_valid_mask,
        aux_visual_depth_valid_mask=aux_visual_depth_valid_mask,
        vlm_intrinsic=vlm_intrinsic,
        vlm_extrinsic=vlm_extrinsic,
        aux_visual_intrinsic=aux_visual_intrinsic,
        aux_visual_extrinsic=aux_visual_extrinsic,
        vlm_vision_tokens=vlm_vision_tokens,
        aux_frustum_vision_tokens=aux_frustum_vision_tokens,
        timestep=gripper_timestep,
        gripper_x0=gripper_tokens_fm,
        scene_flow_xt=scene_flow_xt,
        scene_flow_mask=None if scene_flow is None else scene_flow.token_mask,
        scene_xyz=None if scene_flow is None else scene_flow.xyz0,
        scene_timestep=scene_timestep,
        return_mot_kv=True,
        pe_losses=pe_losses,
    )
    gripper_vf, scene_vf, mot_kv_cache, mot_main_mask = main_out
    mot_action_vf = decoder.mot_action_head(
        noisy_action=mot_action_xt,
        timestep=action_timestep,
        fps=eef.fps,
        horizon=eef.horizon,
        eef_xyz0=eef.xyz0,
        eef_rotgrip0=eef.rotgrip0,
        arm_mask=eef.token_mask,
        main_kv_cache=mot_kv_cache,
        main_mask=mot_main_mask,
    )
    gripper_loss = (
        _latent_vector_field_mse(decoder, gripper_vf, target_gripper_vector_field)
        * gripper.token_mask
    ).sum() / (gripper.token_mask.sum() + 1e-05)
    scene_flow_loss = gripper_loss.new_zeros(())
    if scene_flow is not None:
        scene_flow_loss = (
            _latent_vector_field_mse(decoder, scene_vf, target_scene_flow_vector_field)
            * scene_flow.token_mask
        ).sum() / (scene_flow.token_mask.sum() + 1e-05)
    field_mask = eef.eef_mask[..., None].expand(-1, -1, -1, 10).flatten(start_dim=2)
    action_error = (mot_action_vf - mot_action_target).pow(2)
    field_mask_f = field_mask.to(dtype=action_error.dtype)
    mot_action_loss = (action_error * field_mask_f).sum() / field_mask_f.sum().clamp(min=1.0)
    vf_loss = gripper_loss + scene_flow_loss
    weighted_mot_action_loss = mot_action_loss * float(decoder.config.mot_loss_weight)
    flow_objective = vf_loss + weighted_mot_action_loss
    out = {
        "loss": flow_objective,
        "gripper_loss": gripper_loss.detach(),
        "scene_loss": scene_flow_loss.detach(),
        "mot_action_loss": mot_action_loss.detach(),
        "ae_reconstruction_loss": reconstruction_loss.detach(),
        "gripper_ae_reconstruction_loss": gripper_ae_reconstruction_loss.detach(),
        "scene_ae_reconstruction_loss": scene_flow_ae_reconstruction_loss.detach(),
        "history_ae_reconstruction_loss": history_gripper_ae_reconstruction_loss.detach(),
        "latent_ema_std_mean": latent_ema_std_mean.detach(),
        "latent_batch_std_mean": latent_batch_std_mean.detach(),
    }
    if pe_losses is not None:
        pe_loss = sum(pe_losses, flow_objective.new_zeros(()))
        weighted_pe_loss = pe_weight * pe_loss
        out["loss"] = flow_objective + weighted_pe_loss
        out["frustum_pe_distill_loss"] = pe_loss.detach()
        out["weighted_frustum_pe_distill_loss"] = weighted_pe_loss.detach()
    return out
