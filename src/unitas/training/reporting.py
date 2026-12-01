"""Write training and validation metrics on the main rank."""

import json
import os
from dataclasses import asdict

import torch.distributed as dist


def start_wandb(config, output, *, resume, split_counts, rank, world):
    run = None
    error = [None]
    project = config.wandb.project or os.environ.get("WANDB_PROJECT")
    mode = os.environ.get("WANDB_MODE", config.wandb.mode)
    if rank == 0 and project and mode != "disabled":
        try:
            import wandb

            identity = output / "wandb_run.json"
            existing = json.loads(identity.read_text()) if resume and identity.is_file() else {}
            entity = config.wandb.entity or os.environ.get("WANDB_ENTITY")
            if existing.get("project") != project or (entity and existing.get("entity") != entity):
                existing = {}
            run = wandb.init(
                project=project,
                entity=entity,
                name=config.wandb.name,
                mode=mode,
                dir=str(output.resolve()),
                config=asdict(config),
                id=existing.get("id"),
                resume="allow" if existing and mode == "online" else None,
            )
            run.config.update(
                {"split_counts": split_counts, "world_size": world}, allow_val_change=True
            )
            identity.write_text(
                json.dumps({"project": project, "entity": run.entity, "id": run.id})
            )
        except Exception as exc:
            error[0] = f"W&B initialization failed: {exc}"
    if world > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0]:
        if run is not None:
            run.finish(exit_code=1)
        raise RuntimeError(error[0])
    return run


def _write_metrics(output, record):
    print(json.dumps(record), flush=True)
    with (output / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def log_step(output, logger, step, records):
    for record in records:
        _write_metrics(output, record)
    if logger is not None and records:
        logger.log(
            {
                f"{record['split']}/{key}": value
                for record in records
                for key, value in record.items()
                if key not in {"step", "split"}
            },
            step=step,
            commit=True,
        )
