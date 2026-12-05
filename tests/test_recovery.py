import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from dataloader_recovery import (
    BatchRecord,
    EpochCheckpoint,
    JsonCheckpointStore,
    PinnedMemoryRegistry,
    PrefetchRecord,
    PrefetchState,
    RecoveryPlanner,
    RecoverySnapshot,
    WorkerCheckpoint,
    WorkerState,
    WorkerStatus,
    apply_checkpoint_backfill,
    build_incident_scenario,
    format_text_report,
)
from dataloader_recovery.cli import main


class CanonicalIncidentTests(unittest.TestCase):
    def setUp(self):
        self.scenario = build_incident_scenario()
        self.planner = RecoveryPlanner()
        self.outcome = self.planner.recover(self.scenario.snapshot, self.scenario.registry)
        self.plan = self.outcome.plan

    def test_epoch_and_core_index_lists(self):
        self.assertEqual(self.plan.epoch, 3)
        self.assertTrue(self.plan.pin_memory)
        self.assertEqual(self.plan.duplicate_sample_indices, [4, 6])
        self.assertEqual(self.plan.missing_checkpoint_indices, [5, 7])
        self.assertEqual(self.plan.replay_sample_indices, [4, 6])
        self.assertEqual(self.plan.recovery_action_indices, [4, 5, 6, 7])
        self.assertEqual(self.plan.recoverable_sample_indices, [4, 5, 6, 7])
        self.assertEqual(self.plan.checkpoint_backfill, {"w1": [5, 7]})
        self.assertEqual(self.plan.backfilled_batch_ids, ["e3-w1-b1"])

    def test_duplicates_are_attributed_to_worker_and_generations(self):
        duplicates = {item.sample_index: item for item in self.plan.duplicate_samples}
        self.assertEqual(set(duplicates), {4, 6})
        for sample_index in (4, 6):
            duplicate = duplicates[sample_index]
            self.assertEqual(duplicate.worker_id, "w0")
            self.assertEqual(duplicate.occurrence_count, 2)
            self.assertEqual(duplicate.generations, [1, 2])
            self.assertIn("worker_restart", duplicate.reason)
            sources = [occurrence.source for occurrence in duplicate.occurrences]
            self.assertEqual(sources, ["prefetch", "restart_replay"])
            self.assertEqual(
                [occurrence.batch_id for occurrence in duplicate.occurrences],
                ["e3-w0-b1", "e3-w0-b1"],
            )

    def test_checkpoint_gaps_record_acknowledged_other_worker_progress(self):
        gaps = self.plan.checkpoint_gaps
        self.assertEqual(
            [(gap.sample_index, gap.worker_id, gap.batch_id) for gap in gaps],
            [
                (5, "w1", "e3-w1-b1"),
                (7, "w1", "e3-w1-b1"),
            ],
        )
        self.assertTrue(all(gap.action == "backfill_epoch_checkpoint" for gap in gaps))

    def test_recovery_positions_use_shard_offsets(self):
        w0 = self.plan.positions["w0"]
        self.assertEqual(w0.status, WorkerStatus.RESTARTED.value)
        self.assertEqual(w0.generation, 2)
        self.assertEqual(w0.pid, 4242)
        self.assertEqual(w0.checkpoint_shard_offset, 2)
        self.assertEqual(w0.acknowledged_shard_offset, 2)
        self.assertEqual(w0.resume_shard_offset, 2)
        self.assertEqual(w0.next_sample_index, 4)
        self.assertEqual(w0.planned_offset_after_replay, 4)
        self.assertEqual(w0.replay_sample_indices, [4, 6])
        self.assertEqual(w0.in_flight_sample_indices, [4, 6])
        self.assertEqual(w0.pending_sample_indices, [8, 10])
        self.assertEqual(w0.last_committed_batch_id, "e3-w0-b0")

        w1 = self.plan.positions["w1"]
        self.assertEqual(w1.status, WorkerStatus.RUNNING.value)
        self.assertEqual(w1.generation, 1)
        self.assertEqual(w1.checkpoint_shard_offset, 2)
        self.assertEqual(w1.acknowledged_shard_offset, 4)
        self.assertEqual(w1.resume_shard_offset, 4)
        self.assertEqual(w1.next_sample_index, 9)
        self.assertEqual(w1.checkpoint_backfill_indices, [5, 7])
        self.assertEqual(w1.in_flight_sample_indices, [9, 11])
        self.assertEqual(w1.pending_sample_indices, [])
        self.assertEqual(w1.last_committed_batch_id, "e3-w1-b0")

    def test_pin_buffers_from_dead_generation_are_replaced(self):
        scenario = build_incident_scenario()
        plan = self.planner.plan(scenario.snapshot)
        replay_by_sample = {item.sample_index: item for item in plan.replay_items}

        old_pin_ids = {
            replay_by_sample[index].old_pin_buffer_id
            for index in (4, 6)
        }
        self.assertEqual(len(old_pin_ids), 2)
        for buffer_id in plan.stale_pin_buffer_ids:
            buffer = scenario.registry.get(buffer_id)
            self.assertIsNotNone(buffer)
            self.assertFalse(buffer.active)

        report = scenario.registry.recover_plan(plan)
        self.assertEqual(
            sorted(buffer.sample_index for buffer in report.recreated_buffers),
            [4, 6],
        )
        self.assertEqual(
            sorted(buffer.generation for buffer in report.recreated_buffers),
            [2, 2],
        )
        self.assertTrue(all(buffer.active for buffer in report.recreated_buffers))

        for sample_index in (4, 6):
            item = replay_by_sample[sample_index]
            self.assertIsNotNone(item.replay_pin_buffer_id)
            replacement = scenario.registry.get(item.replay_pin_buffer_id)
            self.assertIsNotNone(replacement)
            self.assertTrue(replacement.active)
            self.assertNotEqual(item.old_pin_buffer_id, item.replay_pin_buffer_id)

        active_samples = {
            buffer.sample_index for buffer in scenario.registry.active_buffers()
        }
        self.assertEqual(active_samples, {4, 6, 9, 11})

    def test_pin_memory_disabled_has_no_buffers_or_stale_ids(self):
        scenario = build_incident_scenario(pin_memory=False)
        outcome = self.planner.recover(scenario.snapshot, scenario.registry)
        plan = outcome.plan
        self.assertFalse(plan.pin_memory)
        self.assertEqual(plan.stale_pin_buffer_ids, [])
        self.assertIsNotNone(outcome.pin_report)
        self.assertEqual(outcome.pin_report.released_buffer_ids, [])
        self.assertEqual(outcome.pin_report.recreated_buffers, [])
        self.assertEqual(
            plan.replay_sample_indices, [4, 6]
        )

    def test_text_report_contains_required_outputs(self):
        report = format_text_report(self.plan, self.outcome.pin_report)
        for expected in (
            "重复样本 (2): [4, 6]",
            "Epoch checkpoint 遗漏样本 (2): [5, 7]",
            "重启后需要重放的预取样本: [4, 6]",
            "恢复位置 (按 worker shard)",
            "sample=4 worker=w0",
            "sample=5 worker=w1",
            "resume=2",
            "next_sample=4",
            "Pin memory 处理",
        ):
            self.assertIn(expected, report)


class WorkerFailureAndRestartTests(unittest.TestCase):
    def test_crashed_worker_without_redelivery_plans_generation_replay(self):
        registry = PinnedMemoryRegistry()
        old_pin_1 = registry.allocate("w0", 1, 1)
        old_pin_2 = registry.allocate("w0", 1, 2)
        registry.release_generation("w0", 1)

        snapshot = RecoverySnapshot(
            epoch=1,
            dataset_size=4,
            workers={
                "w0": WorkerState(
                    worker_id="w0",
                    assigned_indices=[0, 1, 2, 3],
                    generation=1,
                    pid=1001,
                    status=WorkerStatus.CRASHED,
                    restart_count=1,
                )
            },
            prefetches=[
                PrefetchRecord(0, 1, "w0", 1, 0, PrefetchState.ACKNOWLEDGED, "b0"),
                PrefetchRecord(
                    1, 1, "w0", 1, 1, PrefetchState.DELIVERED, "b1",
                    old_pin_1.buffer_id,
                ),
                PrefetchRecord(
                    2, 1, "w0", 1, 2, PrefetchState.QUEUED, "b1",
                    old_pin_2.buffer_id,
                ),
            ],
            batches=[
                BatchRecord(
                    batch_id="b0", epoch=1, worker_id="w0",
                    sample_indices=[0], acknowledged=True, checkpointed=True,
                ),
                BatchRecord(
                    batch_id="b1", epoch=1, worker_id="w0",
                    sample_indices=[1, 2], acknowledged=False,
                    pin_buffer_ids=[old_pin_1.buffer_id, old_pin_2.buffer_id],
                ),
            ],
            checkpoint=EpochCheckpoint(
                epoch=1,
                completed_batch_ids={"b0"},
                workers={
                    "w0": WorkerCheckpoint(
                        worker_id="w0",
                        committed_indices={0},
                        completed_batch_ids={"b0"},
                        next_shard_position=1,
                        last_batch_id="b0",
                    )
                },
            ),
        )

        plan = RecoveryPlanner().plan(snapshot)
        self.assertEqual(plan.replay_sample_indices, [1, 2])
        self.assertEqual(len(plan.duplicate_samples), 0)
        self.assertEqual(plan.positions["w0"].resume_shard_offset, 1)
        self.assertEqual(plan.positions["w0"].next_sample_index, 1)
        self.assertEqual(set(plan.stale_pin_buffer_ids), {
            old_pin_1.buffer_id, old_pin_2.buffer_id
        })

        report = registry.recover_plan(plan)
        self.assertEqual([buffer.sample_index for buffer in report.recreated_buffers], [1, 2])
        self.assertEqual(
            {buffer.generation for buffer in report.recreated_buffers}, {2}
        )

        restarted_worker = replace(
            snapshot.workers["w0"],
            generation=2,
            pid=1002,
            status=WorkerStatus.RESTARTED,
        )
        snapshot_after_restart = replace(
            snapshot,
            workers={"w0": restarted_worker},
            prefetches=snapshot.prefetches + [
                PrefetchRecord(1, 1, "w0", 2, 0, PrefetchState.REPLAYED, "b1"),
                PrefetchRecord(2, 1, "w0", 2, 1, PrefetchState.REPLAYED, "b1"),
            ],
        )
        restart_plan = RecoveryPlanner().plan(snapshot_after_restart)
        self.assertEqual(restart_plan.duplicate_sample_indices, [1, 2])
        self.assertEqual(restart_plan.replay_sample_indices, [1, 2])
        duplicate = restart_plan.duplicate_samples[0]
        self.assertIn("worker_restart", duplicate.reason)


class CheckpointRecoveryTests(unittest.TestCase):
    def test_backfill_save_load_and_replan(self):
        scenario = build_incident_scenario()
        planner = RecoveryPlanner()
        plan = planner.plan(scenario.snapshot)

        reconciled = apply_checkpoint_backfill(scenario.snapshot.checkpoint, plan)
        w1_checkpoint = reconciled.workers["w1"]
        self.assertEqual(w1_checkpoint.committed_indices, {1, 3, 5, 7})
        self.assertEqual(w1_checkpoint.next_shard_position, 4)
        self.assertIn("e3-w1-b1", w1_checkpoint.completed_batch_ids)
        self.assertIn("e3-w1-b1", reconciled.completed_batch_ids)

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "epoch-3-checkpoint.json"
            store = JsonCheckpointStore(checkpoint_path)
            returned_path = store.save(reconciled)
            self.assertEqual(returned_path, checkpoint_path)
            self.assertTrue(checkpoint_path.exists())

            loaded = store.load()
            self.assertEqual(loaded.to_dict(), reconciled.to_dict())

            recovered_snapshot = replace(scenario.snapshot, checkpoint=loaded)
            recovered_plan = planner.plan(recovered_snapshot)
            self.assertEqual(recovered_plan.checkpoint_gaps, [])
            self.assertEqual(
                recovered_plan.missing_checkpoint_indices, []
            )
            self.assertEqual(
                recovered_plan.positions["w1"].resume_shard_offset, 4
            )
            self.assertEqual(
                recovered_plan.positions["w1"].next_sample_index, 9
            )
            self.assertEqual(
                recovered_plan.duplicate_sample_indices, [4, 6]
            )

    def test_missing_checkpoint_file_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = JsonCheckpointStore(Path(temporary_directory) / "missing.json")
            with self.assertRaises(FileNotFoundError):
                store.load()

    def test_checkpoint_epoch_mismatch_is_warning(self):
        scenario = build_incident_scenario()
        snapshot = scenario.snapshot
        stale_checkpoint = replace(snapshot.checkpoint, epoch=2)
        mismatched = replace(snapshot, checkpoint=stale_checkpoint)
        plan = RecoveryPlanner().plan(mismatched)
        self.assertTrue(any("epoch 2" in warning for warning in plan.warnings))


class CliTests(unittest.TestCase):
    def test_json_cli_output_is_valid_and_contains_plan(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["--json"])
        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["plan"]["epoch"], 3)
        self.assertEqual(payload["plan"]["duplicate_sample_indices"], [4, 6])
        self.assertEqual(payload["plan"]["missing_checkpoint_indices"], [5, 7])
        self.assertEqual(payload["plan"]["recoverable_sample_indices"], [4, 5, 6, 7])
        self.assertIn("pin_recovery", payload)
        self.assertEqual(
            [item["sample_index"] for item in payload["pin_recovery"]["recreated_buffers"]],
            [4, 6],
        )

    def test_text_cli_and_checkpoint_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "recovered.json"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main(["--checkpoint-output", str(checkpoint_path)])
            self.assertEqual(exit_code, 0)
            text = output.getvalue()
            self.assertIn("DataLoader Worker 重启恢复报告", text)
            self.assertIn("恢复位置", text)
            self.assertTrue(checkpoint_path.exists())
            loaded = JsonCheckpointStore(checkpoint_path).load()
            self.assertEqual(loaded.epoch, 3)
            self.assertEqual(
                loaded.workers["w1"].committed_indices, {1, 3, 5, 7}
            )

if __name__ == "__main__":
    unittest.main()
