"""Choose an episode reader from the training dataset configuration."""

from importlib import import_module


READERS = {
    "libero": (".libero", "LiberoEpisodeDataset"),
    "robotwin": (".robotwin", "RobotWinEpisodeDataset"),
    "vlabench": (".vlabench", "VLABenchEpisodeDataset"),
}


def open_reader(spec, *, mode, seed, num_gripper_tokens, load_cameras):
    module, name = READERS[spec.domain]
    reader = getattr(import_module(module, __package__), name)
    frame = {"robotwin_coordinate_frame": "bimanual_midpoint"} if spec.domain == "robotwin" else {}
    return reader(
        spec.root,
        horizon=spec.horizon,
        mode=mode,
        seed=seed,
        grid_size=spec.grid_size,
        max_scene_points=spec.max_scene_points,
        num_gripper_tokens_per_arm=num_gripper_tokens,
        scene_drop_rate=spec.scene_drop_rate,
        enable_scene_flow=spec.scene_flow,
        load_cameras=load_cameras,
        center=False,
        **frame,
    )
