"""CLI entry point for the Exness Raw Spread Institutional Market Data Factory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from market_data_factory.audit import run_system_audit
from market_data_factory.canonical import build_all_canonical_bars
from market_data_factory.collector import run_collection
from market_data_factory.costs import compute_cost_schedule
from market_data_factory.inventory import run_history_inventory
from market_data_factory.manifest import build_manifests
from market_data_factory.quality import run_quality_engine
from market_data_factory.reporting import generate_final_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Exness Raw Spread Market Data Factory")
    parser.add_argument(
        "stage",
        choices=["audit", "inventory", "pilot", "full", "process", "all_after_inventory"],
        help="Pipeline stage to run",
    )
    args = parser.parse_args()

    if args.stage == "audit":
        p = run_system_audit()
        print(f"System audit written to: {p}")
    elif args.stage == "inventory":
        rows = run_history_inventory()
        print(f"History inventory completed for {len(rows)} instruments.")
    elif args.stage == "pilot":
        summary = run_collection(mode="pilot")
        print(json.dumps(summary, indent=2))
    elif args.stage == "full":
        summary = run_collection(mode="full")
        print(json.dumps(summary, indent=2))
    elif args.stage == "process":
        q_res = run_quality_engine(tag="full")
        c_counts = build_all_canonical_bars()
        cost_rows = compute_cost_schedule()
        manifest = build_manifests(q_res)
        report_p = generate_final_reports(q_res, cost_rows, c_counts)
        print(f"Processed {manifest['total_files']} files. Final report: {report_p}")
    elif args.stage == "all_after_inventory":
        print("--- Running 30-day pilot ---")
        run_collection(mode="pilot")
        print("--- Running full extraction ---")
        run_collection(mode="full")
        print("--- Running quality engine ---")
        q_res = run_quality_engine(tag="full")
        print("--- Building canonical bars ---")
        c_counts = build_all_canonical_bars()
        print("--- Computing spread & cost schedule ---")
        cost_rows = compute_cost_schedule()
        print("--- Building manifest ---")
        manifest = build_manifests(q_res)
        print("--- Generating final reports ---")
        report_p = generate_final_reports(q_res, cost_rows, c_counts)
        print(f"DONE! Total manifested files: {manifest['total_files']}. Final report: {report_p}")


if __name__ == "__main__":
    main()
