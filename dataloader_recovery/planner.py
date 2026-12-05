"""Deterministic recovery planning for a DataLoader worker incident."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from .model import (
    BatchRecord,
    CheckpointGap,
    DuplicateSample,
    Occurrence,
    PrefetchRecord,
    PrefetchState,
    RecoveryPlan,
    RecoveryPosition,
    RecoverySnapshot,
    ReplayItem,
    WorkerState,
    WorkerStatus,
)
from .pin_memory import PinRecoveryReport


@dataclass
class RecoveryOutcome:
    plan: RecoveryPlan
    pin_report: Optional[PinRecoveryReport] = None


class RecoveryPlanner:
    """Reconcile worker observations, acknowledgements and epoch checkpoints."""

    def plan(self, snapshot: RecoverySnapshot) -> RecoveryPlan:
        warnings = list(snapshot.validate())
        epoch = snapshot.epoch
        workers = snapshot.workers
        checkpoint = snapshot.checkpoint

        prefetches = [record for record in snapshot.prefetches if record.epoch == epoch]
        batches = [batch for batch in snapshot.batches if batch.epoch == epoch]

        duplicates = self._find_duplicates(workers, prefetches, batches)
        acknowledged_by_worker = self._acknowledged_samples(prefetches, batches)
        checkpoint_committed = self._checkpoint_committed_samples(checkpoint, batches)
        gaps = self._find_checkpoint_gaps(checkpoint, batches, warnings)
        replay_items = self._find_replay_items(
            workers, prefetches, batches, acknowledged_by_worker
        )
        backfill, backfilled_batch_ids = self._build_backfill(gaps)
        positions = self._build_positions(
            snapshot,
            checkpoint_committed,
            acknowledged_by_worker,
            backfill,
            replay_items,
            prefetches,
        )
        stale_pin_buffer_ids = self._find_stale_pin_buffers(workers, prefetches, batches)
        actions = self._build_actions(
            snapshot, duplicates, gaps, replay_items, backfill, stale_pin_buffer_ids
        )

        return RecoveryPlan(
            epoch=epoch,
            pin_memory=snapshot.pin_memory,
            duplicate_samples=duplicates,
            checkpoint_gaps=gaps,
            replay_items=replay_items,
            checkpoint_backfill=backfill,
            backfilled_batch_ids=backfilled_batch_ids,
            positions=positions,
            stale_pin_buffer_ids=sorted(stale_pin_buffer_ids),
            warnings=warnings,
            actions=actions,
        )

    def recover(
        self,
        snapshot: RecoverySnapshot,
        pin_registry: Optional[object] = None,
    ) -> RecoveryOutcome:
        plan = self.plan(snapshot)
        pin_report = None
        if pin_registry is not None:
            pin_report = pin_registry.recover_plan(plan)
        return RecoveryOutcome(plan=plan, pin_report=pin_report)

    @staticmethod
    def _prefix_cursor(assigned_indices: List[int], selected: Set[int]) -> int:
        cursor = 0
        for sample_index in assigned_indices:
            if sample_index in selected:
                cursor += 1
            else:
                break
        return cursor

    @staticmethod
    def _is_dead_generation(worker: WorkerState, generation: int) -> bool:
        if generation < worker.generation:
            return True
        if worker.status == WorkerStatus.CRASHED and generation == worker.generation:
            return True
        return False

    def _acknowledged_samples(
        self,
        prefetches: List[PrefetchRecord],
        batches: List[BatchRecord],
    ) -> Dict[str, Set[int]]:
        acknowledged: Dict[str, Set[int]] = defaultdict(set)
        for batch in batches:
            if batch.acknowledged:
                acknowledged[batch.worker_id].update(batch.sample_indices)
        for record in prefetches:
            if record.state == PrefetchState.ACKNOWLEDGED:
                acknowledged[record.worker_id].add(record.sample_index)
        return dict(acknowledged)

    def _checkpoint_committed_samples(
        self,
        checkpoint: object,
        batches: List[BatchRecord],
    ) -> Dict[str, Set[int]]:
        committed: Dict[str, Set[int]] = {}
        for worker_id, worker_checkpoint in checkpoint.workers.items():
            indices = set(worker_checkpoint.committed_indices)
            for batch in batches:
                if batch.worker_id != worker_id:
                    continue
                durable_in_global = batch.batch_id in checkpoint.completed_batch_ids
                durable_in_worker = (
                    batch.batch_id in worker_checkpoint.completed_batch_ids
                )
                if durable_in_global or durable_in_worker:
                    indices.update(batch.sample_indices)
            committed[worker_id] = indices
        return committed

    def _collect_occurrences(
        self,
        prefetches: List[PrefetchRecord],
        batches: List[BatchRecord],
    ) -> List[Occurrence]:
        occurrences: List[Occurrence] = []
        represented_batch_keys: Set[tuple] = set()

        for record in prefetches:
            source = (
                "restart_replay"
                if record.state == PrefetchState.REPLAYED
                else "prefetch"
            )
            occurrences.append(
                Occurrence(
                    sample_index=record.sample_index,
                    worker_id=record.worker_id,
                    generation=record.generation,
                    source=source,
                    state=record.state.value,
                    sequence=record.sequence,
                    batch_id=record.batch_id,
                )
            )
            if record.batch_id is not None:
                represented_batch_keys.add(
                    (record.sample_index, record.batch_id, record.generation)
                )

        for batch in batches:
            for position, sample_index in enumerate(batch.sample_indices):
                key = (sample_index, batch.batch_id, batch.generation)
                if key in represented_batch_keys:
                    continue
                occurrences.append(
                    Occurrence(
                        sample_index=sample_index,
                        worker_id=batch.worker_id,
                        generation=batch.generation,
                        source="batch",
                        state="acknowledged" if batch.acknowledged else "unacknowledged",
                        sequence=batch.order * 1000 + position,
                        batch_id=batch.batch_id,
                    )
                )
        return occurrences

    def _find_duplicates(
        self,
        workers: Dict[str, WorkerState],
        prefetches: List[PrefetchRecord],
        batches: List[BatchRecord],
    ) -> List[DuplicateSample]:
        occurrences = self._collect_occurrences(prefetches, batches)
        by_sample: Dict[int, List[Occurrence]] = defaultdict(list)
        for occurrence in occurrences:
            by_sample[occurrence.sample_index].append(occurrence)

        duplicates: List[DuplicateSample] = []
        for sample_index in sorted(by_sample):
            sample_occurrences = sorted(
                by_sample[sample_index], key=lambda item: (item.generation, item.sequence)
            )
            worker_ids = sorted({item.worker_id for item in sample_occurrences})

            if len(worker_ids) > 1:
                reasons = ["sample_delivered_or_assigned_to_multiple_workers"]
                duplicates.append(
                    DuplicateSample(
                        sample_index=sample_index,
                        worker_id="|".join(worker_ids),
                        occurrences=sample_occurrences,
                        reason=";".join(reasons),
                        action="resolve_worker_ownership_before_replay",
                    )
                )

            by_worker: Dict[str, List[Occurrence]] = defaultdict(list)
            for occurrence in sample_occurrences:
                by_worker[occurrence.worker_id].append(occurrence)

            for worker_id in sorted(by_worker):
                worker_occurrences = by_worker[worker_id]
                if len(worker_occurrences) < 2:
                    continue
                worker = workers[worker_id]
                generations = sorted({item.generation for item in worker_occurrences})
                reasons: List[str] = []
                if any(item.source == "restart_replay" for item in worker_occurrences):
                    reasons.append(
                        "unacknowledged_prefetch_redelivered_after_worker_restart"
                    )
                if any(item.generation < worker.generation for item in worker_occurrences):
                    reasons.append("observation_includes_dead_worker_generation")
                if len(generations) == 1:
                    reasons.append("duplicate_queue_entry_within_same_generation")
                batch_ids = {
                    item.batch_id for item in worker_occurrences if item.batch_id
                }
                if len(batch_ids) > 1:
                    reasons.append("same_sample_seen_in_multiple_batches")
                if not reasons:
                    reasons.append("repeated_sample_observation")

                duplicates.append(
                    DuplicateSample(
                        sample_index=sample_index,
                        worker_id=worker_id,
                        occurrences=worker_occurrences,
                        reason=";".join(reasons),
                        action=(
                            "deduplicate_by_epoch_worker_sample_and_replay_once"
                        ),
                    )
                )

        return sorted(
            duplicates,
            key=lambda item: (item.sample_index, item.worker_id),
        )

    def _find_checkpoint_gaps(
        self,
        checkpoint: object,
        batches: List[BatchRecord],
        warnings: List[str],
    ) -> List[CheckpointGap]:
        gaps_by_key: Dict[tuple, CheckpointGap] = {}
        for batch in sorted(batches, key=lambda item: item.order):
            worker_checkpoint = checkpoint.workers.get(batch.worker_id)
            durable_batch = (
                batch.batch_id in checkpoint.completed_batch_ids
                or (
                    worker_checkpoint is not None
                    and batch.batch_id in worker_checkpoint.completed_batch_ids
                )
            )
            durable_indices = (
                worker_checkpoint is not None
                and all(
                    sample_index in worker_checkpoint.committed_indices
                    for sample_index in batch.sample_indices
                )
            )

            if batch.acknowledged and not (durable_batch or durable_indices):
                for sample_index in batch.sample_indices:
                    key = (batch.worker_id, sample_index)
                    if key not in gaps_by_key:
                        gaps_by_key[key] = CheckpointGap(
                            sample_index=sample_index,
                            worker_id=batch.worker_id,
                            batch_id=batch.batch_id,
                            generation=batch.generation,
                        )
            elif (batch.checkpointed or durable_batch or durable_indices) and not batch.acknowledged:
                warnings.append(
                    "batch {} is checkpointed but not acknowledged; "
                    "checkpoint may be ahead of trainer confirmation".format(batch.batch_id)
                )

        return [gaps_by_key[key] for key in sorted(gaps_by_key)]

    @staticmethod
    def _build_backfill(
        gaps: List[CheckpointGap],
    ) -> tuple:
        backfill: Dict[str, List[int]] = defaultdict(list)
        batch_ids: List[str] = []
        seen_samples: Set[tuple] = set()
        for gap in gaps:
            key = (gap.worker_id, gap.sample_index)
            if key not in seen_samples:
                backfill[gap.worker_id].append(gap.sample_index)
                seen_samples.add(key)
            if gap.batch_id not in batch_ids:
                batch_ids.append(gap.batch_id)
        return dict(backfill), batch_ids

    def _find_replay_items(
        self,
        workers: Dict[str, WorkerState],
        prefetches: List[PrefetchRecord],
        batches: List[BatchRecord],
        acknowledged_by_worker: Dict[str, Set[int]],
    ) -> List[ReplayItem]:
        items: Dict[tuple, ReplayItem] = {}

        def add_item(
            worker_id: str,
            sample_index: int,
            old_generation: int,
            batch_id: Optional[str],
            pin_buffer_id: Optional[str],
        ) -> None:
            worker = workers[worker_id]
            acknowledged = acknowledged_by_worker.get(worker_id, set())
            if sample_index in acknowledged:
                return
            key = (worker_id, sample_index)
            position = worker.shard_position_of(sample_index)
            new_generation = (
                worker.generation
                if worker.status == WorkerStatus.RESTARTED
                else worker.generation + 1
            )
            if key not in items:
                items[key] = ReplayItem(
                    sample_index=sample_index,
                    worker_id=worker_id,
                    shard_position=position if position is not None else -1,
                    old_generation=old_generation,
                    new_generation=new_generation,
                    batch_id=batch_id,
                    old_pin_buffer_id=pin_buffer_id,
                )

        for record in sorted(
            prefetches, key=lambda item: (item.worker_id, item.sequence, item.sample_index)
        ):
            if record.state == PrefetchState.ACKNOWLEDGED:
                continue
            worker = workers[record.worker_id]
            if not self._is_dead_generation(worker, record.generation):
                continue
            add_item(
                record.worker_id,
                record.sample_index,
                record.generation,
                record.batch_id,
                record.pin_buffer_id,
            )

        for batch in sorted(batches, key=lambda item: item.order):
            worker = workers[batch.worker_id]
            if batch.acknowledged or not self._is_dead_generation(worker, batch.generation):
                continue
            for position, sample_index in enumerate(batch.sample_indices):
                pin_buffer_id = (
                    batch.pin_buffer_ids[position]
                    if position < len(batch.pin_buffer_ids)
                    else (batch.pin_buffer_ids[0] if batch.pin_buffer_ids else None)
                )
                add_item(
                    batch.worker_id,
                    sample_index,
                    batch.generation,
                    batch.batch_id,
                    pin_buffer_id,
                )

        return sorted(
            items.values(),
            key=lambda item: (item.worker_id, item.shard_position, item.sample_index),
        )

    def _build_positions(
        self,
        snapshot: RecoverySnapshot,
        checkpoint_committed: Dict[str, Set[int]],
        acknowledged_by_worker: Dict[str, Set[int]],
        backfill: Dict[str, List[int]],
        replay_items: List[ReplayItem],
        prefetches: List[PrefetchRecord],
    ) -> Dict[str, RecoveryPosition]:
        positions: Dict[str, RecoveryPosition] = {}
        checkpoint = snapshot.checkpoint

        for worker_id, worker in sorted(snapshot.workers.items()):
            assigned = list(worker.assigned_indices)
            worker_checkpoint = checkpoint.workers.get(worker_id)
            committed = checkpoint_committed.get(worker_id, set())
            acknowledged = acknowledged_by_worker.get(worker_id, set())

            if worker_checkpoint is not None and worker_checkpoint.next_shard_position is not None:
                checkpoint_cursor = worker_checkpoint.next_shard_position
            else:
                checkpoint_cursor = self._prefix_cursor(assigned, committed)
            checkpoint_cursor = max(0, min(checkpoint_cursor, len(assigned)))
            acknowledged_cursor = self._prefix_cursor(assigned, acknowledged)

            worker_replays = [item for item in replay_items if item.worker_id == worker_id]
            replay_indices = [item.sample_index for item in worker_replays]
            replay_positions = [
                item.shard_position for item in worker_replays if item.shard_position >= 0
            ]

            if replay_indices:
                resume_offset = min(
                    checkpoint_cursor,
                    acknowledged_cursor,
                    min(replay_positions) if replay_positions else checkpoint_cursor,
                )
            else:
                resume_offset = max(checkpoint_cursor, acknowledged_cursor)
            resume_offset = max(0, min(resume_offset, len(assigned)))
            next_sample_index = (
                assigned[resume_offset] if resume_offset < len(assigned) else None
            )
            planned_offset_after_replay = (
                max(replay_positions) + 1 if replay_positions else None
            )

            latest_generation = worker.generation
            in_flight = sorted(
                {
                    record.sample_index
                    for record in prefetches
                    if record.worker_id == worker_id
                    and record.generation == latest_generation
                    and record.state != PrefetchState.ACKNOWLEDGED
                }
            )
            accounted = (
                committed
                | acknowledged
                | {record.sample_index for record in prefetches if record.worker_id == worker_id}
                | set(replay_indices)
            )
            pending = [sample_index for sample_index in assigned if sample_index not in accounted]

            last_batch_id = worker_checkpoint.last_batch_id if worker_checkpoint else None
            if last_batch_id is None:
                acknowledged_batches = [
                    batch.batch_id
                    for batch in snapshot.batches
                    if batch.worker_id == worker_id and batch.acknowledged
                ]
                if acknowledged_batches:
                    last_batch_id = sorted(acknowledged_batches)[-1]

            positions[worker_id] = RecoveryPosition(
                epoch=snapshot.epoch,
                worker_id=worker_id,
                status=worker.status.value,
                generation=worker.generation,
                pid=worker.pid,
                assigned_size=len(assigned),
                checkpoint_shard_offset=checkpoint_cursor,
                acknowledged_shard_offset=acknowledged_cursor,
                resume_shard_offset=resume_offset,
                next_sample_index=next_sample_index,
                planned_offset_after_replay=planned_offset_after_replay,
                last_committed_batch_id=last_batch_id,
                checkpoint_backfill_indices=list(backfill.get(worker_id, [])),
                replay_sample_indices=replay_indices,
                in_flight_sample_indices=in_flight,
                pending_sample_indices=pending,
            )
        return positions

    def _find_stale_pin_buffers(
        self,
        workers: Dict[str, WorkerState],
        prefetches: List[PrefetchRecord],
        batches: List[BatchRecord],
    ) -> Set[str]:
        stale: Set[str] = set()
        for record in prefetches:
            worker = workers[record.worker_id]
            if record.pin_buffer_id and self._is_dead_generation(worker, record.generation):
                stale.add(record.pin_buffer_id)
        for batch in batches:
            worker = workers[batch.worker_id]
            if self._is_dead_generation(worker, batch.generation):
                stale.update(
                    buffer_id
                    for buffer_id in batch.pin_buffer_ids
                    if buffer_id
                )
        return stale

    @staticmethod
    def _build_actions(
        snapshot: RecoverySnapshot,
        duplicates: List[DuplicateSample],
        gaps: List[CheckpointGap],
        replay_items: List[ReplayItem],
        backfill: Dict[str, List[int]],
        stale_pin_buffer_ids: Set[str],
    ) -> List[str]:
        actions: List[str] = []
        for duplicate in duplicates:
            actions.append(
                "Deduplicate sample {} on worker {} ({} occurrences; {}).".format(
                    duplicate.sample_index,
                    duplicate.worker_id,
                    duplicate.occurrence_count,
                    duplicate.reason,
                )
            )
        for gap in gaps:
            actions.append(
                "Backfill epoch {} checkpoint for worker {} sample {} from batch {}.".format(
                    snapshot.epoch, gap.worker_id, gap.sample_index, gap.batch_id
                )
            )
        for item in replay_items:
            actions.append(
                "Restart worker {} generation {} and replay sample {} at shard offset {} "
                "(old generation {}).".format(
                    item.worker_id,
                    item.new_generation,
                    item.sample_index,
                    item.shard_position,
                    item.old_generation,
                )
            )
        if backfill:
            actions.append(
                "Persist reconciled epoch {} checkpoint: {}.".format(
                    snapshot.epoch,
                    {worker_id: indices for worker_id, indices in sorted(backfill.items())},
                )
            )
        if stale_pin_buffer_ids:
            actions.append(
                "Release {} stale pinned buffer(s) from dead worker process generations.".format(
                    len(stale_pin_buffer_ids)
                )
            )
        if snapshot.pin_memory and replay_items:
            actions.append(
                "Allocate replacement pinned buffers for {} replayed sample(s).".format(
                    len(replay_items)
                )
            )
        if not actions:
            actions.append("No recovery action required; checkpoint and runtime state agree.")
        return actions
