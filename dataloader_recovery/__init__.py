"""Dependency-free DataLoader worker restart recovery toolkit."""

from .checkpoint import JsonCheckpointStore, apply_checkpoint_backfill
from .model import (
    BatchRecord,
    CheckpointGap,
    DuplicateSample,
    EpochCheckpoint,
    Occurrence,
    PrefetchRecord,
    PrefetchState,
    RecoveryPlan,
    RecoveryPosition,
    RecoverySnapshot,
    RecoveryStateError,
    ReplayItem,
    WorkerCheckpoint,
    WorkerState,
    WorkerStatus,
)
from .pin_memory import PinnedMemoryRegistry, PinnedBuffer, PinRecoveryReport
from .planner import RecoveryOutcome, RecoveryPlanner
from .report import format_text_report
from .scenario import (
    DEMO_DATASET_SIZE,
    DEMO_EPOCH,
    DEMO_NUM_WORKERS,
    IncidentScenario,
    build_demo_snapshot,
    build_incident_scenario,
    worker_shard,
)

__version__ = "1.0.0"

__all__ = [
    "BatchRecord",
    "CheckpointGap",
    "DEMO_DATASET_SIZE",
    "DEMO_EPOCH",
    "DEMO_NUM_WORKERS",
    "DuplicateSample",
    "EpochCheckpoint",
    "IncidentScenario",
    "JsonCheckpointStore",
    "Occurrence",
    "PinRecoveryReport",
    "PinnedBuffer",
    "PinnedMemoryRegistry",
    "PrefetchRecord",
    "PrefetchState",
    "RecoveryOutcome",
    "RecoveryPlan",
    "RecoveryPlanner",
    "RecoveryPosition",
    "RecoverySnapshot",
    "RecoveryStateError",
    "ReplayItem",
    "WorkerCheckpoint",
    "WorkerState",
    "WorkerStatus",
    "apply_checkpoint_backfill",
    "build_demo_snapshot",
    "build_incident_scenario",
    "format_text_report",
    "worker_shard",
]
