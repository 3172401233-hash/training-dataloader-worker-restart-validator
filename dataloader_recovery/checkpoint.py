"""Epoch checkpoint serialization and recovery backfill."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Union

from .model import EpochCheckpoint, RecoveryPlan


class JsonCheckpointStore:
    """Read and write an epoch checkpoint as deterministic JSON.

    The checkpoint contains sample indices and worker cursors only.  It never
    opens a dataset or reads sample payloads.
    """

    def __init__(self, path: Union[os.PathLike, str]) -> None:
        self.path = Path(path)

    def save(self, checkpoint: EpochCheckpoint) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(checkpoint.to_dict(), indent=2, sort_keys=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=self.path.name + ".",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.write("\n")
            os.replace(temporary_name, self.path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
            raise
        return self.path

    def load(self) -> EpochCheckpoint:
        if not self.path.exists():
            raise FileNotFoundError("checkpoint file does not exist: {}".format(self.path))
        with self.path.open("r", encoding="utf-8") as handle:
            data: Dict[str, Any] = json.load(handle)
        return EpochCheckpoint.from_dict(data)


def apply_checkpoint_backfill(
    checkpoint: EpochCheckpoint,
    plan: RecoveryPlan,
) -> EpochCheckpoint:
    """Copy acknowledged-but-uncheckpointed progress into the checkpoint.

    The returned checkpoint is mutated in place and also returned for
    convenience.  ``RecoveryPosition.recovered_cursor`` is represented by
    ``checkpoint_shard_offset`` after this call when the planner's reconciled
    cursor is authoritative.
    """
    checkpoint.epoch = plan.epoch

    for batch_id in plan.backfilled_batch_ids:
        checkpoint.completed_batch_ids.add(batch_id)

    for worker_id, sample_indices in plan.checkpoint_backfill.items():
        worker_checkpoint = checkpoint.worker_checkpoint(worker_id)
        position = plan.positions.get(worker_id)
        worker_checkpoint.committed_indices.update(sample_indices)
        for gap in plan.checkpoint_gaps:
            if gap.worker_id == worker_id:
                worker_checkpoint.completed_batch_ids.add(gap.batch_id)
                if worker_checkpoint.last_batch_id is None or gap.batch_id > (
                    worker_checkpoint.last_batch_id or ""
                ):
                    worker_checkpoint.last_batch_id = gap.batch_id
        if position is not None:
            worker_checkpoint.next_shard_position = max(
                worker_checkpoint.next_shard_position or 0,
                position.acknowledged_shard_offset,
            )

    return checkpoint
