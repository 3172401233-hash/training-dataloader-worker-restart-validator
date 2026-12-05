"""Deterministic incident scenario using synthetic in-memory indices.

No dataset files, network access or PyTorch installation are required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .model import (
    BatchRecord,
    EpochCheckpoint,
    PrefetchRecord,
    PrefetchState,
    RecoverySnapshot,
    WorkerCheckpoint,
    WorkerState,
    WorkerStatus,
)
from .pin_memory import PinnedMemoryRegistry


DEMO_EPOCH = 3
DEMO_DATASET_SIZE = 12
DEMO_NUM_WORKERS = 2


def worker_shard(
    worker_id: str,
    dataset_size: int = DEMO_DATASET_SIZE,
    num_workers: int = DEMO_NUM_WORKERS,
) -> List[int]:
    rank = int(worker_id.replace("worker", "").replace("w", ""))
    return list(range(rank, dataset_size, num_workers))


@dataclass
class IncidentScenario:
    snapshot: RecoverySnapshot
    registry: PinnedMemoryRegistry
    crash_released_pin_ids: List[str]


def build_incident_scenario(pin_memory: bool = True) -> IncidentScenario:
    """Build the canonical incident described in the task.

    Timeline:

    * epoch 3 has 12 synthetic indices split across ``w0`` and ``w1``.
    * ``w0`` generation 1 acknowledges ``[0, 2]`` and its checkpoint is
      durable.  Its unacknowledged prefetch batch ``[4, 6]`` is in flight.
    * ``w0`` crashes; generation 1 pinned buffers are invalidated.
    * ``w0`` restarts as generation 2 and replays ``[4, 6]``, producing
      duplicate delivery observations.
    * Healthy ``w1`` acknowledges ``[1, 3]`` and ``[5, 7]``, but the epoch
      checkpoint only contains ``[1, 3]``.  Its next prefetch batch is
      ``[9, 11]``.
    """
    registry = PinnedMemoryRegistry(enabled=pin_memory, default_size_bytes=128)
    pin_ids: Dict[tuple, Optional[str]] = {}

    def pin(worker_id: str, generation: int, sample_index: int) -> Optional[str]:
        buffer = registry.allocate(worker_id, generation, sample_index)
        return buffer.buffer_id if buffer is not None else None

    for sample_index in (0, 2, 4, 6):
        pin_ids[("w0", 1, sample_index)] = pin("w0", 1, sample_index)
    for sample_index in (1, 3, 5, 7, 9, 11):
        pin_ids[("w1", 1, sample_index)] = pin("w1", 1, sample_index)

    for key in (
        ("w0", 1, 0),
        ("w0", 1, 2),
        ("w1", 1, 1),
        ("w1", 1, 3),
        ("w1", 1, 5),
        ("w1", 1, 7),
    ):
        buffer_id = pin_ids[key]
        if buffer_id:
            registry.release(buffer_id)

    crash_released_pin_ids = registry.release_generation("w0", 1)

    workers = {
        "w0": WorkerState(
            worker_id="w0",
            assigned_indices=worker_shard("w0"),
            generation=2,
            pid=4242,
            status=WorkerStatus.RESTARTED,
            restart_count=1,
        ),
        "w1": WorkerState(
            worker_id="w1",
            assigned_indices=worker_shard("w1"),
            generation=1,
            pid=4243,
            status=WorkerStatus.RUNNING,
            restart_count=0,
        ),
    }

    checkpoint = EpochCheckpoint(
        epoch=DEMO_EPOCH,
        completed_batch_ids={"e3-w0-b0", "e3-w1-b0"},
        workers={
            "w0": WorkerCheckpoint(
                worker_id="w0",
                committed_indices={0, 2},
                completed_batch_ids={"e3-w0-b0"},
                next_shard_position=2,
                last_batch_id="e3-w0-b0",
            ),
            "w1": WorkerCheckpoint(
                worker_id="w1",
                committed_indices={1, 3},
                completed_batch_ids={"e3-w1-b0"},
                next_shard_position=2,
                last_batch_id="e3-w1-b0",
            ),
        },
    )

    batches = [
        BatchRecord(
            batch_id="e3-w0-b0",
            epoch=DEMO_EPOCH,
            worker_id="w0",
            sample_indices=[0, 2],
            generation=1,
            acknowledged=True,
            checkpointed=True,
            pin_buffer_ids=[pin_ids[("w0", 1, 0)], pin_ids[("w0", 1, 2)]],
            order=0,
        ),
        BatchRecord(
            batch_id="e3-w0-b1",
            epoch=DEMO_EPOCH,
            worker_id="w0",
            sample_indices=[4, 6],
            generation=1,
            acknowledged=False,
            checkpointed=False,
            pin_buffer_ids=[pin_ids[("w0", 1, 4)], pin_ids[("w0", 1, 6)]],
            order=1,
        ),
        BatchRecord(
            batch_id="e3-w1-b0",
            epoch=DEMO_EPOCH,
            worker_id="w1",
            sample_indices=[1, 3],
            generation=1,
            acknowledged=True,
            checkpointed=True,
            pin_buffer_ids=[pin_ids[("w1", 1, 1)], pin_ids[("w1", 1, 3)]],
            order=2,
        ),
        BatchRecord(
            batch_id="e3-w1-b1",
            epoch=DEMO_EPOCH,
            worker_id="w1",
            sample_indices=[5, 7],
            generation=1,
            acknowledged=True,
            checkpointed=False,
            pin_buffer_ids=[pin_ids[("w1", 1, 5)], pin_ids[("w1", 1, 7)]],
            order=3,
        ),
        BatchRecord(
            batch_id="e3-w1-b2",
            epoch=DEMO_EPOCH,
            worker_id="w1",
            sample_indices=[9, 11],
            generation=1,
            acknowledged=False,
            checkpointed=False,
            pin_buffer_ids=[pin_ids[("w1", 1, 9)], pin_ids[("w1", 1, 11)]],
            order=4,
        ),
    ]

    prefetches = [
        PrefetchRecord(0, DEMO_EPOCH, "w0", 1, 0, PrefetchState.ACKNOWLEDGED, "e3-w0-b0", pin_ids[("w0", 1, 0)]),
        PrefetchRecord(2, DEMO_EPOCH, "w0", 1, 1, PrefetchState.ACKNOWLEDGED, "e3-w0-b0", pin_ids[("w0", 1, 2)]),
        PrefetchRecord(4, DEMO_EPOCH, "w0", 1, 2, PrefetchState.DELIVERED, "e3-w0-b1", pin_ids[("w0", 1, 4)]),
        PrefetchRecord(6, DEMO_EPOCH, "w0", 1, 3, PrefetchState.DELIVERED, "e3-w0-b1", pin_ids[("w0", 1, 6)]),
        PrefetchRecord(4, DEMO_EPOCH, "w0", 2, 0, PrefetchState.REPLAYED, "e3-w0-b1", None, queue_position=0),
        PrefetchRecord(6, DEMO_EPOCH, "w0", 2, 1, PrefetchState.REPLAYED, "e3-w0-b1", None, queue_position=1),
        PrefetchRecord(1, DEMO_EPOCH, "w1", 1, 0, PrefetchState.ACKNOWLEDGED, "e3-w1-b0", pin_ids[("w1", 1, 1)]),
        PrefetchRecord(3, DEMO_EPOCH, "w1", 1, 1, PrefetchState.ACKNOWLEDGED, "e3-w1-b0", pin_ids[("w1", 1, 3)]),
        PrefetchRecord(5, DEMO_EPOCH, "w1", 1, 2, PrefetchState.ACKNOWLEDGED, "e3-w1-b1", pin_ids[("w1", 1, 5)]),
        PrefetchRecord(7, DEMO_EPOCH, "w1", 1, 3, PrefetchState.ACKNOWLEDGED, "e3-w1-b1", pin_ids[("w1", 1, 7)]),
        PrefetchRecord(9, DEMO_EPOCH, "w1", 1, 4, PrefetchState.QUEUED, "e3-w1-b2", pin_ids[("w1", 1, 9)], queue_position=0),
        PrefetchRecord(11, DEMO_EPOCH, "w1", 1, 5, PrefetchState.QUEUED, "e3-w1-b2", pin_ids[("w1", 1, 11)], queue_position=1),
    ]

    snapshot = RecoverySnapshot(
        epoch=DEMO_EPOCH,
        workers=workers,
        prefetches=prefetches,
        batches=batches,
        checkpoint=checkpoint,
        dataset_size=DEMO_DATASET_SIZE,
        pin_memory=pin_memory,
    )
    return IncidentScenario(
        snapshot=snapshot,
        registry=registry,
        crash_released_pin_ids=crash_released_pin_ids,
    )


def build_demo_snapshot(pin_memory: bool = True) -> RecoverySnapshot:
    return build_incident_scenario(pin_memory=pin_memory).snapshot
