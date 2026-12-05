"""Human-readable Chinese recovery report formatting."""

from __future__ import annotations

from typing import Optional

from .model import RecoveryPlan
from .pin_memory import PinRecoveryReport


def _format_index_list(values) -> str:
    if not values:
        return "无"
    return "[" + ", ".join(str(value) for value in values) + "]"


def format_text_report(
    plan: RecoveryPlan,
    pin_report: Optional[PinRecoveryReport] = None,
) -> str:
    lines = []
    lines.append("DataLoader Worker 重启恢复报告")
    lines.append("=" * 48)
    lines.append(
        "Epoch: {}    Pin memory: {}".format(
            plan.epoch, "enabled" if plan.pin_memory else "disabled"
        )
    )
    lines.append("")

    lines.append("重复样本 ({}): {}".format(
        len(plan.duplicate_sample_indices),
        _format_index_list(plan.duplicate_sample_indices),
    ))
    for duplicate in plan.duplicate_samples:
        lines.append(
            "  - sample={} worker={} 出现={} 次 generations={}".format(
                duplicate.sample_index,
                duplicate.worker_id,
                duplicate.occurrence_count,
                _format_index_list(duplicate.generations),
            )
        )
        lines.append("    原因: {}".format(duplicate.reason))
        lines.append("    处理: {}".format(duplicate.action))
        for occurrence in duplicate.occurrences:
            lines.append(
                "    attempt: gen={} source={} state={} seq={} batch={}".format(
                    occurrence.generation,
                    occurrence.source,
                    occurrence.state,
                    occurrence.sequence,
                    occurrence.batch_id or "-",
                )
            )
    if not plan.duplicate_samples:
        lines.append("  无重复")
    lines.append("")

    lines.append("Epoch checkpoint 遗漏样本 ({}): {}".format(
        len(plan.missing_checkpoint_indices),
        _format_index_list(plan.missing_checkpoint_indices),
    ))
    for gap in plan.checkpoint_gaps:
        lines.append(
            "  - sample={} worker={} batch={} generation={}".format(
                gap.sample_index, gap.worker_id, gap.batch_id, gap.generation
            )
        )
    if not plan.checkpoint_gaps:
        lines.append("  无遗漏")
    lines.append("")

    lines.append("重启后需要重放的预取样本: {}".format(
        _format_index_list(plan.replay_sample_indices)
    ))
    lines.append("Checkpoint 回填:")
    if plan.checkpoint_backfill:
        for worker_id, indices in sorted(plan.checkpoint_backfill.items()):
            lines.append("  - {} -> {}".format(worker_id, _format_index_list(indices)))
    else:
        lines.append("  无需回填")
    lines.append("重启后可恢复样本 (去重/重放/回填): {}".format(
        _format_index_list(plan.recoverable_sample_indices)
    ))
    lines.append("")

    lines.append("恢复位置 (按 worker shard):")
    for worker_id, position in sorted(plan.positions.items()):
        lines.append(
            "  - {} [{} gen={} pid={}]".format(
                worker_id, position.status, position.generation, position.pid
            )
        )
        lines.append(
            "    shard_offset: checkpoint={} acknowledged={} resume={} "
            "next_sample={}".format(
                position.checkpoint_shard_offset,
                position.acknowledged_shard_offset,
                position.resume_shard_offset,
                position.next_sample_index,
            )
        )
        if position.planned_offset_after_replay is not None:
            lines.append(
                "    replay 完成后的目标 shard_offset: {}".format(
                    position.planned_offset_after_replay
                )
            )
        lines.append("    replay={}".format(_format_index_list(position.replay_sample_indices)))
        lines.append("    in_flight={}".format(_format_index_list(position.in_flight_sample_indices)))
        lines.append("    pending={}".format(_format_index_list(position.pending_sample_indices)))
        if position.checkpoint_backfill_indices:
            lines.append(
                "    checkpoint_backfill={}".format(
                    _format_index_list(position.checkpoint_backfill_indices)
                )
            )
        lines.append("    last_committed_batch={}".format(
            position.last_committed_batch_id or "-"
        ))
    lines.append("")

    lines.append("Pin memory 处理:")
    if pin_report is not None:
        lines.append("  释放失效缓冲: {}".format(_format_index_list(pin_report.released_buffer_ids)))
        recreated = [
            "{}@{}".format(buffer.sample_index, buffer.buffer_id)
            for buffer in pin_report.recreated_buffers
        ]
        lines.append("  重建 replay 缓冲: {}".format(_format_index_list(recreated)))
    else:
        lines.append("  待释放失效缓冲: {}".format(_format_index_list(plan.stale_pin_buffer_ids)))
        if plan.pin_memory and plan.replay_items:
            lines.append("  重放样本需要新的 pinned buffer")
    lines.append("")

    if plan.warnings:
        lines.append("警告:")
        for warning in plan.warnings:
            lines.append("  - {}".format(warning))
        lines.append("")

    lines.append("建议动作:")
    for action in plan.actions:
        lines.append("  - {}".format(action))
    return "\n".join(lines)
