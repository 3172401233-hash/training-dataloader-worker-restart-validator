"""Core state models for deterministic DataLoader worker recovery.

This module intentionally uses only the Python standard library and Python
3.8-compatible typing.  The objects describe a recovery snapshot assembled
from worker/runtime observations; they do not read a real dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set


class RecoveryError(ValueError):
    """Base class for recovery-state errors."""


class RecoveryStateError(RecoveryError):
    """Raised when a recovery snapshot is internally inconsistent."""


class WorkerStatus(str, Enum):
    RUNNING = "running"
    CRASHED = "crashed"
    RESTARTED = "restarted"


class PrefetchState(str, Enum):
    QUEUED = "queued"
    DELIVERED = "delivered"
    ACKNOWLEDGED = "acknowledged"
    REPLAYED = "replayed"


@dataclass
class WorkerState:
    """Static assignment and process-generation information for one worker."""

    worker_id: str
    assigned_indices: List[int]
    generation: int = 1
    pid: Optional[int] = None
    status: WorkerStatus = WorkerStatus.RUNNING
    restart_count: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.status, str):
            self.status = WorkerStatus(self.status)

    def shard_position_of(self, sample_index: int) -> Optional[int]:
        """Return the zero-based position of ``sample_index`` in this shard."""
        try:
            return self.assigned_indices.index(sample_index)
        except ValueError:
            return None


@dataclass
class PrefetchRecord:
    """One observed sample in a worker prefetch/output queue.

    A new ``generation`` after a worker process restart is the key process
    boundary.  A record with ``state=REPLAYED`` is the redelivery caused by
    an unacknowledged queue entry from a dead generation.
    """

    sample_index: int
    epoch: int
    worker_id: str
    generation: int
    sequence: int
    state: PrefetchState
    batch_id: Optional[str] = None
    pin_buffer_id: Optional[str] = None
    queue_position: Optional[int] = None

    def __post_init__(self) -> None:
        if isinstance(self.state, str):
            self.state = PrefetchState(self.state)


@dataclass
class BatchRecord:
    """A batch handed to the trainer and its acknowledgement/checkpoint flags."""

    batch_id: str
    epoch: int
    worker_id: str
    sample_indices: List[int]
    generation: int = 1
    acknowledged: bool = False
    checkpointed: bool = False
    pin_buffer_ids: List[Optional[str]] = field(default_factory=list)
    order: int = 0


@dataclass
class WorkerCheckpoint:
    """Durable checkpoint position for one worker shard."""

    worker_id: str
    committed_indices: Set[int] = field(default_factory=set)
    completed_batch_ids: Set[str] = field(default_factory=set)
    next_shard_position: Optional[int] = None
    last_batch_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "committed_indices": sorted(self.committed_indices),
            "completed_batch_ids": sorted(self.completed_batch_ids),
            "next_shard_position": self.next_shard_position,
            "last_batch_id": self.last_batch_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkerCheckpoint":
        return cls(
            worker_id=str(data["worker_id"]),
            committed_indices=set(int(index) for index in data.get("committed_indices", [])),
            completed_batch_ids=set(str(batch_id) for batch_id in data.get("completed_batch_ids", [])),
            next_shard_position=data.get("next_shard_position"),
            last_batch_id=data.get("last_batch_id"),
        )


@dataclass
class EpochCheckpoint:
    """Epoch checkpoint containing per-worker shard positions."""

    epoch: int
    workers: Dict[str, WorkerCheckpoint] = field(default_factory=dict)
    completed_batch_ids: Set[str] = field(default_factory=set)

    def worker_checkpoint(self, worker_id: str) -> WorkerCheckpoint:
        if worker_id not in self.workers:
            self.workers[worker_id] = WorkerCheckpoint(worker_id=worker_id)
        return self.workers[worker_id]

    def committed_indices(self) -> Set[int]:
        result: Set[int] = set()
        for worker_checkpoint in self.workers.values():
            result.update(worker_checkpoint.committed_indices)
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "completed_batch_ids": sorted(self.completed_batch_ids),
            "workers": {
                worker_id: worker_checkpoint.to_dict()
                for worker_id, worker_checkpoint in sorted(self.workers.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpochCheckpoint":
        return cls(
            epoch=int(data["epoch"]),
            completed_batch_ids=set(str(batch_id) for batch_id in data.get("completed_batch_ids", [])),
            workers={
                worker_id: WorkerCheckpoint.from_dict(worker_data)
                for worker_id, worker_data in data.get("workers", {}).items()
            },
        )


@dataclass
class RecoverySnapshot:
    """All inputs needed to reconstruct recovery after a worker incident."""

    epoch: int
    workers: Dict[str, WorkerState]
    prefetches: List[PrefetchRecord] = field(default_factory=list)
    batches: List[BatchRecord] = field(default_factory=list)
    checkpoint: EpochCheckpoint = field(default_factory=lambda: EpochCheckpoint(epoch=0))
    dataset_size: Optional[int] = None
    pin_memory: bool = True

    def validate(self) -> List[str]:
        """Validate structural ownership and return non-fatal warnings."""
        warnings: List[str] = []
        if not self.workers:
            raise RecoveryStateError("recovery snapshot requires at least one worker")
        if self.checkpoint.epoch != self.epoch:
            warnings.append(
                "checkpoint epoch {} does not match snapshot epoch {}".format(
                    self.checkpoint.epoch, self.epoch
                )
            )

        owner_by_sample: Dict[int, str] = {}
        for worker in self.workers.values():
            for sample_index in worker.assigned_indices:
                previous_owner = owner_by_sample.get(sample_index)
                if previous_owner is not None and previous_owner != worker.worker_id:
                    warnings.append(
                        "sample {} is assigned to both {} and {}".format(
                            sample_index, previous_owner, worker.worker_id
                        )
                    )
                owner_by_sample[sample_index] = worker.worker_id

        for record in self.prefetches:
            if record.epoch != self.epoch:
                warnings.append(
                    "prefetch sample {} belongs to epoch {}; ignored by current epoch {}".format(
                        record.sample_index, record.epoch, self.epoch
                    )
                )
            worker = self.workers.get(record.worker_id)
            if worker is None:
                raise RecoveryStateError(
                    "prefetch record references unknown worker {}".format(record.worker_id)
                )
            position = worker.shard_position_of(record.sample_index)
            if position is None:
                warnings.append(
                    "sample {} is not in {} assigned shard".format(
                        record.sample_index, record.worker_id
                    )
                )

        for batch in self.batches:
            if batch.epoch != self.epoch:
                warnings.append(
                    "batch {} belongs to epoch {}; ignored by current epoch {}".format(
                        batch.batch_id, batch.epoch, self.epoch
                    )
                )
            if batch.worker_id not in self.workers:
                raise RecoveryStateError(
                    "batch {} references unknown worker {}".format(
                        batch.batch_id, batch.worker_id
                    )
                )
            for sample_index in batch.sample_indices:
                worker = self.workers[batch.worker_id]
                if worker.shard_position_of(sample_index) is None:
                    warnings.append(
                        "batch {} contains sample {} outside {} shard".format(
                            batch.batch_id, sample_index, batch.worker_id
                        )
                    )

        if self.dataset_size is not None:
            for sample_index in owner_by_sample:
                if sample_index < 0 or sample_index >= self.dataset_size:
                    raise RecoveryStateError(
                        "sample index {} is outside dataset size {}".format(
                            sample_index, self.dataset_size
                        )
                    )
        return warnings


@dataclass
class Occurrence:
    sample_index: int
    worker_id: str
    generation: int
    source: str
    state: str
    sequence: int
    batch_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "worker_id": self.worker_id,
            "generation": self.generation,
            "source": self.source,
            "state": self.state,
            "sequence": self.sequence,
            "batch_id": self.batch_id,
        }


@dataclass
class DuplicateSample:
    sample_index: int
    worker_id: str
    occurrences: List[Occurrence]
    reason: str
    action: str

    @property
    def occurrence_count(self) -> int:
        return len(self.occurrences)

    @property
    def generations(self) -> List[int]:
        return sorted({occurrence.generation for occurrence in self.occurrences})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "worker_id": self.worker_id,
            "occurrence_count": self.occurrence_count,
            "generations": self.generations,
            "reason": self.reason,
            "action": self.action,
            "occurrences": [occurrence.to_dict() for occurrence in self.occurrences],
        }


@dataclass
class CheckpointGap:
    sample_index: int
    worker_id: str
    batch_id: str
    generation: int
    reason: str = "acknowledged_batch_not_recorded_in_epoch_checkpoint"
    action: str = "backfill_epoch_checkpoint"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "worker_id": self.worker_id,
            "batch_id": self.batch_id,
            "generation": self.generation,
            "reason": self.reason,
            "action": self.action,
        }


@dataclass
class ReplayItem:
    sample_index: int
    worker_id: str
    shard_position: int
    old_generation: int
    new_generation: int
    batch_id: Optional[str]
    old_pin_buffer_id: Optional[str]
    replay_pin_buffer_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "worker_id": self.worker_id,
            "shard_position": self.shard_position,
            "old_generation": self.old_generation,
            "new_generation": self.new_generation,
            "batch_id": self.batch_id,
            "old_pin_buffer_id": self.old_pin_buffer_id,
            "replay_pin_buffer_id": self.replay_pin_buffer_id,
        }


@dataclass
class RecoveryPosition:
    epoch: int
    worker_id: str
    status: str
    generation: int
    pid: Optional[int]
    assigned_size: int
    checkpoint_shard_offset: int
    acknowledged_shard_offset: int
    resume_shard_offset: int
    next_sample_index: Optional[int]
    planned_offset_after_replay: Optional[int]
    last_committed_batch_id: Optional[str]
    checkpoint_backfill_indices: List[int]
    replay_sample_indices: List[int]
    in_flight_sample_indices: List[int]
    pending_sample_indices: List[int]

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class RecoveryPlan:
    epoch: int
    pin_memory: bool
    duplicate_samples: List[DuplicateSample]
    checkpoint_gaps: List[CheckpointGap]
    replay_items: List[ReplayItem]
    checkpoint_backfill: Dict[str, List[int]]
    backfilled_batch_ids: List[str]
    positions: Dict[str, RecoveryPosition]
    stale_pin_buffer_ids: List[str]
    warnings: List[str]
    actions: List[str]

    @property
    def duplicate_sample_indices(self) -> List[int]:
        return sorted({item.sample_index for item in self.duplicate_samples})

    @property
    def missing_checkpoint_indices(self) -> List[int]:
        return sorted({item.sample_index for item in self.checkpoint_gaps})

    @property
    def replay_sample_indices(self) -> List[int]:
        return sorted({item.sample_index for item in self.replay_items})

    @property
    def recovery_action_indices(self) -> List[int]:
        """Samples requiring replay or checkpoint reconciliation."""
        return sorted(
            set(self.duplicate_sample_indices)
            | set(self.missing_checkpoint_indices)
            | set(self.replay_sample_indices)
        )

    @property
    def recoverable_sample_indices(self) -> List[int]:
        """Samples that can be recovered by dedup, replay or checkpoint backfill."""
        return self.recovery_action_indices

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "pin_memory": self.pin_memory,
            "duplicate_sample_indices": self.duplicate_sample_indices,
            "missing_checkpoint_indices": self.missing_checkpoint_indices,
            "replay_sample_indices": self.replay_sample_indices,
            "recovery_action_indices": self.recovery_action_indices,
            "recoverable_sample_indices": self.recoverable_sample_indices,
            "checkpoint_backfill": {
                worker_id: list(indices)
                for worker_id, indices in sorted(self.checkpoint_backfill.items())
            },
            "backfilled_batch_ids": list(self.backfilled_batch_ids),
            "duplicate_samples": [item.to_dict() for item in self.duplicate_samples],
            "checkpoint_gaps": [item.to_dict() for item in self.checkpoint_gaps],
            "replay_items": [item.to_dict() for item in self.replay_items],
            "recovery_positions": {
                worker_id: position.to_dict()
                for worker_id, position in sorted(self.positions.items())
            },
            "stale_pin_buffer_ids": list(self.stale_pin_buffer_ids),
            "warnings": list(self.warnings),
            "actions": list(self.actions),
        }
