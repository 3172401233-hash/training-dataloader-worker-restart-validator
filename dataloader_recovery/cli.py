"""Command-line entry point for the synthetic recovery demo."""

from __future__ import annotations

import argparse
import json
from typing import List, Optional, Sequence

from .checkpoint import JsonCheckpointStore, apply_checkpoint_backfill
from .planner import RecoveryPlanner
from .report import format_text_report
from .scenario import build_incident_scenario


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dataloader_recovery",
        description=(
            "Compute DataLoader worker-restart recovery from synthetic state. "
            "This demo does not read a real dataset."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON instead of the Chinese text report",
    )
    parser.add_argument(
        "--no-pin",
        action="store_true",
        help="model pin_memory=False and skip pinned-buffer allocation",
    )
    parser.add_argument(
        "--checkpoint-output",
        help="write the reconciled epoch checkpoint JSON to this path",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    scenario = build_incident_scenario(pin_memory=not args.no_pin)
    planner = RecoveryPlanner()
    outcome = planner.recover(scenario.snapshot, scenario.registry)
    plan = outcome.plan

    if args.checkpoint_output:
        reconciled_checkpoint = apply_checkpoint_backfill(
            scenario.snapshot.checkpoint, plan
        )
        JsonCheckpointStore(args.checkpoint_output).save(reconciled_checkpoint)

    if args.json:
        payload = {"plan": plan.to_dict()}
        if outcome.pin_report is not None:
            payload["pin_recovery"] = outcome.pin_report.to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(format_text_report(plan, outcome.pin_report))
        if args.checkpoint_output:
            print("\nReconciled checkpoint written to: {}".format(args.checkpoint_output))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
