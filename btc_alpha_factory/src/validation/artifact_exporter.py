"""Atomic SHA-256 Artifact Contract Publisher & Validator (`src/validation/artifact_exporter.py`)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import BASE_DIR
from src.features import FEATURE_COLUMNS

DEFAULT_RESULTS_DIR = BASE_DIR / "results"
DEFAULT_LEADERBOARD_PATH = DEFAULT_RESULTS_DIR / "leaderboard.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def feature_columns_sha256() -> str:
    return hashlib.sha256(",".join(FEATURE_COLUMNS).encode("utf-8")).hexdigest().lower()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def export_leaderboard_atomic(
    promoted_sleeves: List[Dict[str, Any]],
    data_window: Dict[str, Any],
    factory_snapshot_id: str = "MILESTONE_03_RESEARCH_RUN",
    leaderboard_path: Path = DEFAULT_LEADERBOARD_PATH,
) -> Path:
    """Atomically publish `leaderboard.json` (`schema_version == '2.0.0'`) after verifying all SHA-256 hashes."""
    results_dir = leaderboard_path.parent
    results_dir.mkdir(parents=True, exist_ok=True)

    # Verify every promoted sleeve's artifact files exist and match declared SHA-256 BEFORE publishing
    for sl in promoted_sleeves:
        arts = sl.get("artifacts", {})
        for pk, hk in (
            ("hmm_weights_path", "hmm_weights_sha256"),
            ("meta_weights_path", "meta_weights_sha256"),
            ("psi_baseline_path", "psi_baseline_sha256"),
        ):
            fp = (results_dir / str(arts[pk])).resolve()
            if not fp.exists():
                raise FileNotFoundError(f"Cannot export leaderboard: missing {fp}")
            actual = sha256_file(fp)
            if actual != str(arts[hk]).lower():
                raise ValueError(f"SHA-256 mismatch during export on {fp}")

    payload: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "factory_commit_or_snapshot": factory_snapshot_id,
        "data_window": {
            "symbol": data_window.get("symbol", "BTCUSDT"),
            "start_utc": data_window.get("start_utc", "2025-12-01T00:00:00Z"),
            "end_utc": data_window.get("end_utc", "2026-12-09T23:59:00Z"),
            "contiguous_1m_bars": int(data_window.get("contiguous_1m_bars", 538_533)),
            "feature_columns_sha256": feature_columns_sha256(),
        },
        "promoted_sleeves": promoted_sleeves,
    }
    _atomic_write_json(leaderboard_path, payload)
    return leaderboard_path


def validate_artifact_contract(leaderboard_path: Path = DEFAULT_LEADERBOARD_PATH) -> Tuple[bool, str, int]:
    """Validate `leaderboard.json` schema v2.0.0 and SHA-256 digests of every promoted sleeve."""
    if not leaderboard_path.exists():
        return False, f"Leaderboard not found at {leaderboard_path}", 0

    try:
        raw = json.loads(leaderboard_path.read_text(encoding="utf-8"))
        if str(raw.get("schema_version")) != "2.0.0":
            return False, f"Invalid schema_version: {raw.get('schema_version')}", 0
        sleeves = raw.get("promoted_sleeves", [])
        if not isinstance(sleeves, list):
            return False, "'promoted_sleeves' must be a list", 0

        results_dir = leaderboard_path.parent
        for sl in sleeves:
            arts = sl.get("artifacts", {})
            for pk, hk in (
                ("hmm_weights_path", "hmm_weights_sha256"),
                ("meta_weights_path", "meta_weights_sha256"),
                ("psi_baseline_path", "psi_baseline_sha256"),
            ):
                rel_p = arts.get(pk)
                exp_h = arts.get(hk)
                if not rel_p or not exp_h:
                    return False, f"Sleeve {sl.get('sa_id')} missing {pk}/{hk}", len(sleeves)
                fp = (results_dir / str(rel_p)).resolve()
                if not fp.exists():
                    return False, f"Missing artifact file: {rel_p}", len(sleeves)
                if sha256_file(fp) != str(exp_h).lower():
                    return False, f"SHA-256 tamper detected on {rel_p}", len(sleeves)
        return True, f"CONTRACT_VALID (schema=2.0.0, promoted_sleeves={len(sleeves)})", len(sleeves)
    except Exception as exc:
        return False, f"Contract validation error: {exc}", 0
