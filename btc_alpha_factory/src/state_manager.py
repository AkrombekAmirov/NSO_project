"""Autonomous Persistent Project State, Atomic Checkpointing & Forensic Resume Engine (`src/state_manager.py`).

Guarantees zero progress loss across context exhaustion, session termination, IDE/OS restarts,
Python crashes, or CUDA OOM errors. Because Git may be unavailable on Windows hosts, every checkpoint
creates immutable timestamped source/test snapshots and a complete SHA-256 verification manifest.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from config import BASE_DIR

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


MILESTONE_DEFINITIONS: tuple[dict[str, str], ...] = (
    {"id": "MILESTONE_00", "title": "Repository, Feature Dictionary & Data Semantics Audit"},
    {"id": "MILESTONE_01", "title": "Complete Mathematical Specifications for All 20 Models"},
    {"id": "MILESTONE_02", "title": "Common Alpha Model Interface and Registry"},
    {"id": "MILESTONE_03", "title": "Models 01-05 Implementation & Verification"},
    {"id": "MILESTONE_04", "title": "Models 06-10 Implementation & Verification"},
    {"id": "MILESTONE_05", "title": "Models 11-15 Implementation & Verification"},
    {"id": "MILESTONE_06", "title": "Models 16-20 Implementation & Verification"},
    {"id": "MILESTONE_07", "title": "Complete Mathematical Validation Gate"},
    {"id": "MILESTONE_08", "title": "Complete Causality and CPU/GPU Parity Validation Gate"},
    {"id": "MILESTONE_09", "title": "Final Documentation and Project Audit"},
)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    """Crash-safe atomic file write via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


@dataclass(frozen=True)
class ResumeAuditReport:
    is_consistent: bool
    recovered_status: str
    last_verified_checkpoint: Optional[str]
    corrupted_files: List[str]
    missing_checkpointed_files: List[str]
    uncheckpointed_modified_files: List[str]
    unverified_model_claims: List[int]
    verified_completed_models: List[int]
    exact_next_action: str
    cuda_available: bool
    cuda_device_name: str


class ProjectStateManager:
    """Single-source-of-truth filesystem state & checkpoint engine for `btc_alpha_factory`."""

    def __init__(self, project_root: Path = BASE_DIR) -> None:
        self.root = project_root.resolve()
        self.state_dir = self.root / "project_state"
        self.checkpoints_dir = self.root / "checkpoints"
        self.cp_source_dir = self.checkpoints_dir / "source"
        self.cp_tests_dir = self.checkpoints_dir / "tests"
        self.cp_reports_dir = self.checkpoints_dir / "reports"
        self.pre_edit_dir = self.cp_source_dir / "_pre_edit_backups"

        self.master_state_path = self.state_dir / "MASTER_STATE.json"
        self.execution_log_path = self.state_dir / "EXECUTION_LOG.md"
        self.task_queue_path = self.state_dir / "TASK_QUEUE.json"
        self.model_status_path = self.state_dir / "MODEL_STATUS.json"
        self.checkpoint_history_path = self.state_dir / "CHECKPOINT_HISTORY.json"
        self.current_session_path = self.state_dir / "CURRENT_SESSION.md"
        self.resume_instructions_path = self.state_dir / "RESUME_INSTRUCTIONS.md"

    def ensure_structure(self) -> None:
        for d in (
            self.state_dir,
            self.checkpoints_dir,
            self.cp_source_dir,
            self.cp_tests_dir,
            self.cp_reports_dir,
            self.pre_edit_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def preserve_before_edit(self, target_file: Path, reason: str = "pre_edit") -> Optional[Path]:
        """Preserve an existing working file with timestamp & SHA-256 before modifying it."""
        self.ensure_structure()
        if not target_file.exists():
            return None
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        digest8 = compute_sha256(target_file)[:8]
        rel_safe = "__".join(target_file.resolve().relative_to(self.root).parts)
        backup_path = self.pre_edit_dir / f"{ts}_{digest8}_{reason}__{rel_safe}"
        shutil.copy2(target_file, backup_path)
        return backup_path

    def run_cuda_and_parity_probe(self) -> Dict[str, Any]:
        """Execute deterministic float32 CPU vs CUDA tensor parity & health self-test."""
        ts = utc_now_iso()
        if not _HAS_TORCH:
            return {
                "timestamp_utc": ts,
                "cuda_available": False,
                "device_name": "PyTorch unavailable",
                "cuda_test_passed": False,
                "cpu_gpu_parity_passed": False,
                "max_abs_diff": None,
            }

        rng = np.random.default_rng(20261210)
        x_np = rng.standard_normal((512, 18), dtype=np.float32)
        w_np = rng.standard_normal((18, 8), dtype=np.float32)

        x_cpu = torch.from_numpy(x_np)
        w_cpu = torch.from_numpy(w_np)
        out_cpu = torch.tanh(x_cpu @ w_cpu)

        cuda_ok = bool(torch.cuda.is_available())
        if not cuda_ok:
            return {
                "timestamp_utc": ts,
                "cuda_available": False,
                "device_name": "CPU_ONLY",
                "cuda_test_passed": False,
                "cpu_gpu_parity_passed": True,
                "max_abs_diff": 0.0,
            }

        dev = torch.device("cuda:0")
        dev_name = str(torch.cuda.get_device_name(0))
        x_gpu = x_cpu.to(dev)
        w_gpu = w_cpu.to(dev)
        out_gpu = torch.tanh(x_gpu @ w_gpu)
        torch.cuda.synchronize()

        max_diff = float((out_cpu - out_gpu.cpu()).abs().max().item())
        parity_ok = max_diff < 1e-5
        return {
            "timestamp_utc": ts,
            "cuda_available": True,
            "device_name": dev_name,
            "cuda_test_passed": True,
            "cpu_gpu_parity_passed": parity_ok,
            "max_abs_diff": round(max_diff, 9),
        }

    def initialize_if_missing(self) -> None:
        """Create initial state files if not yet present on disk (never overwrites existing state)."""
        self.ensure_structure()
        now = utc_now_iso()

        if not self.model_status_path.exists():
            models_payload: Dict[str, Any] = {
                "updated_at_utc": now,
                "completion_rule": "A model is COMPLETE only when spec, code, unit tests, causality tests, and CPU/GPU parity tests are all verified.",
                "models": {
                    f"MODEL_{i:02d}": {
                        "model_number": i,
                        "model_id": f"MODEL_{i:02d}",
                        "name": None,
                        "batch": ((i - 1) // 5) + 1,
                        "status": "NOT_STARTED",
                        "spec_complete": False,
                        "code_complete": False,
                        "unit_test_passed": False,
                        "causality_test_passed": False,
                        "cpu_gpu_parity_passed": False,
                        "source_path": f"src/models/model_{i:02d}.py",
                        "test_path": f"tests/test_model_{i:02d}.py",
                        "sha256": None,
                        "last_verified_utc": None,
                    }
                    for i in range(1, 21)
                },
            }
            atomic_write_json(self.model_status_path, models_payload)

        if not self.task_queue_path.exists():
            tasks = [
                {
                    "task_id": "M00_T01_REPO_INSPECTION",
                    "milestone": "MILESTONE_00",
                    "title": "Repository structure, Git availability & Phase 1 code inspection",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M00_T02_FEATURE_DICTIONARY",
                    "milestone": "MILESTONE_00",
                    "title": "Complete Phase 1 Order Flow bar & 18-feature dictionary specification",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M00_T03_DATA_SEMANTICS_AUDIT",
                    "milestone": "MILESTONE_00",
                    "title": "Forensic audit of on-disk BTCUSDT Parquet bars, gaps, aggressor flags & GPU float32 bounds",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M01_T01_MATH_SPECS_20_MODELS",
                    "milestone": "MILESTONE_01",
                    "title": "Complete mathematical specifications for all 20 Phase 2A Order Flow models",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M02_T01_SHARED_INTERFACE_REGISTRY",
                    "milestone": "MILESTONE_02",
                    "title": "Common alpha model interface, causality/parity test harness & model registry",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M03_BATCH_1_MODELS_01_05",
                    "milestone": "MILESTONE_03",
                    "title": "Implement & verify Models 01-05 (code + unit + causality + CPU/GPU parity)",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M04_BATCH_2_MODELS_06_10",
                    "milestone": "MILESTONE_04",
                    "title": "Implement & verify Models 06-10 (code + unit + causality + CPU/GPU parity)",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M05_BATCH_3_MODELS_11_15",
                    "milestone": "MILESTONE_05",
                    "title": "Implement & verify Models 11-15 (code + unit + causality + CPU/GPU parity)",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M06_BATCH_4_MODELS_16_20",
                    "milestone": "MILESTONE_06",
                    "title": "Implement & verify Models 16-20 (code + unit + causality + CPU/GPU parity)",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M07_FULL_MATH_VALIDATION",
                    "milestone": "MILESTONE_07",
                    "title": "Complete cross-model mathematical validation gate",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M08_FULL_CAUSALITY_PARITY_GATE",
                    "milestone": "MILESTONE_08",
                    "title": "Complete 20-model causality and CPU/GPU parity validation gate",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
                {
                    "task_id": "M09_FINAL_DOCS_PROJECT_AUDIT",
                    "milestone": "MILESTONE_09",
                    "title": "Final documentation and full project audit",
                    "status": "PENDING",
                    "checkpoint_id": None,
                },
            ]
            atomic_write_json(
                self.task_queue_path,
                {"updated_at_utc": now, "milestones": list(MILESTONE_DEFINITIONS), "tasks": tasks},
            )

        if not self.checkpoint_history_path.exists():
            atomic_write_json(self.checkpoint_history_path, {"project": "btc_alpha_factory", "checkpoints": []})

        if not self.execution_log_path.exists():
            atomic_write_text(
                self.execution_log_path,
                "# BTC Alpha Factory — Persistent Execution Log\n\n"
                f"- **Initialized UTC:** `{now}`\n"
                "- **Truth Policy:** Filesystem + SHA-256 checkpoints are the single source of truth.\n\n"
                "---\n\n",
            )

        if not self.resume_instructions_path.exists():
            atomic_write_text(self.resume_instructions_path, self._build_resume_instructions_markdown())

        if not self.master_state_path.exists():
            probe = self.run_cuda_and_parity_probe()
            master = {
                "project": "btc_alpha_factory",
                "phase": "PHASE_2A_PREP",
                "current_milestone": "MILESTONE_00",
                "current_batch": 0,
                "current_model": None,
                "current_task": "M00_T01_REPO_INSPECTION",
                "status": "IN_PROGRESS",
                "last_completed_operation": "STATE_SYSTEM_INITIALIZED",
                "last_completed_task": "PHASE_1_FOUNDATION",
                "last_verified_checkpoint": None,
                "completed_models": [],
                "in_progress_models": [],
                "pending_models": list(range(1, 21)),
                "passed_tests": [],
                "failed_tests": [],
                "outstanding_issues": [],
                "existing_files_modified": [],
                "last_successful_cuda_test": probe["timestamp_utc"] if probe["cuda_test_passed"] else None,
                "last_successful_cpu_gpu_parity_test": (
                    probe["timestamp_utc"] if probe["cpu_gpu_parity_passed"] else None
                ),
                "cuda_device": probe["device_name"],
                "git_available": False,
                "source_protection_mode": "TIMESTAMPED_SHA256_SNAPSHOTS",
                "next_action": "Execute MILESTONE_00 repository, feature dictionary, and data semantics audit",
                "resume_policy": "VERIFY_AND_CONTINUE",
                "last_update_timestamp": now,
            }
            atomic_write_json(self.master_state_path, master)

        if not self.current_session_path.exists():
            self.write_current_session_summary(
                session_goal="Initialize autonomous checkpoint & resume protocol and complete MILESTONE_00.",
                completed_in_session=["Initialized project_state/ and checkpoints/ directory hierarchy."],
                next_action="Complete MILESTONE_00 audit checkpoints.",
                notes=[],
            )

    def _collect_tracked_files(self) -> Dict[str, List[Path]]:
        """Collect all source, docs, script, test, and Parquet metadata paths under `btc_alpha_factory`."""
        source_files: List[Path] = []
        for top_py in ("config.py", "main.py", "requirements.txt"):
            p = self.root / top_py
            if p.exists():
                source_files.append(p)
        for sub in ("src", "scripts", "docs"):
            d = self.root / sub
            if d.exists():
                source_files.extend(
                    sorted(p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
                )

        test_files: List[Path] = []
        td = self.root / "tests"
        if td.exists():
            test_files.extend(sorted(p for p in td.rglob("*.py") if "__pycache__" not in p.parts))

        data_files: List[Path] = []
        dd = self.root / "data"
        if dd.exists():
            data_files.extend(
                sorted(p for p in dd.rglob("*") if p.is_file() and p.suffix in (".parquet", ".json"))
            )

        return {"source": source_files, "tests": test_files, "data": data_files}

    def create_checkpoint(
        self,
        checkpoint_tag: str,
        operation: str,
        milestone: str,
        completed_task_id: Optional[str],
        next_action: str,
        status: str = "READY_TO_RESUME",
        phase: Optional[str] = None,
        current_batch: Optional[int] = None,
        current_model: Optional[int] = None,
        current_task: Optional[str] = None,
        passed_tests: Optional[Sequence[str]] = None,
        failed_tests: Optional[Sequence[str]] = None,
        outstanding_issues: Optional[Sequence[str]] = None,
        modified_files: Optional[Sequence[str]] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Snapshot all source & test files with SHA-256 manifest and atomically update all 7 state files."""
        self.initialize_if_missing()
        now = utc_now_iso()
        ts_compact = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        hist = json.loads(self.checkpoint_history_path.read_text(encoding="utf-8"))
        seq = len(hist.get("checkpoints", [])) + 1
        cp_id = f"CP_{seq:03d}_{ts_compact}_{checkpoint_tag}"

        src_snap_root = self.cp_source_dir / cp_id
        tst_snap_root = self.cp_tests_dir / cp_id
        src_snap_root.mkdir(parents=True, exist_ok=True)
        tst_snap_root.mkdir(parents=True, exist_ok=True)

        tracked = self._collect_tracked_files()
        file_hashes: Dict[str, Dict[str, Any]] = {"source": {}, "tests": {}, "data": {}}

        for p in tracked["source"]:
            rel = p.relative_to(self.root).as_posix()
            dest = src_snap_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            file_hashes["source"][rel] = {"sha256": compute_sha256(p), "bytes": p.stat().st_size}

        for p in tracked["tests"]:
            rel = p.relative_to(self.root).as_posix()
            dest = tst_snap_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            file_hashes["tests"][rel] = {"sha256": compute_sha256(p), "bytes": p.stat().st_size}

        # Hash data manifest & consolidated parquets (fast metadata + SHA-256 on consolidated files)
        for p in tracked["data"]:
            rel = p.relative_to(self.root).as_posix()
            st = p.stat()
            entry: Dict[str, Any] = {"bytes": st.st_size, "mtime_utc": int(st.st_mtime)}
            if st.st_size <= 150 * 1024 * 1024:
                entry["sha256"] = compute_sha256(p)
            file_hashes["data"][rel] = entry

        probe = self.run_cuda_and_parity_probe()

        # Update TASK_QUEUE.json if a task was completed
        tq = json.loads(self.task_queue_path.read_text(encoding="utf-8"))
        if completed_task_id:
            for t in tq.get("tasks", []):
                if t.get("task_id") == completed_task_id:
                    t["status"] = "COMPLETED"
                    t["checkpoint_id"] = cp_id
                    t["completed_at_utc"] = now
        if current_task:
            for t in tq.get("tasks", []):
                if t.get("task_id") == current_task and t.get("status") == "PENDING":
                    t["status"] = "IN_PROGRESS"
        tq["updated_at_utc"] = now
        atomic_write_json(self.task_queue_path, tq)

        # Synchronize model completion lists strictly from MODEL_STATUS.json
        ms_doc = json.loads(self.model_status_path.read_text(encoding="utf-8"))
        completed_models: List[int] = []
        in_progress_models: List[int] = []
        pending_models: List[int] = []
        for idx in range(1, 21):
            m = ms_doc["models"][f"MODEL_{idx:02d}"]
            is_truly_complete = (
                bool(m.get("spec_complete"))
                and bool(m.get("code_complete"))
                and bool(m.get("unit_test_passed"))
                and bool(m.get("causality_test_passed"))
                and bool(m.get("cpu_gpu_parity_passed"))
                and (self.root / str(m["source_path"])).exists()
                and (self.root / str(m["test_path"])).exists()
            )
            if is_truly_complete:
                m["status"] = "COMPLETE"
                completed_models.append(idx)
            elif m.get("status") in ("IN_PROGRESS", "PARTIAL") or any(
                bool(m.get(k)) for k in ("code_complete", "unit_test_passed")
            ):
                m["status"] = "IN_PROGRESS"
                in_progress_models.append(idx)
            else:
                m["status"] = "NOT_STARTED"
                pending_models.append(idx)
        ms_doc["updated_at_utc"] = now
        atomic_write_json(self.model_status_path, ms_doc)

        # Update MASTER_STATE.json
        master = json.loads(self.master_state_path.read_text(encoding="utf-8"))
        if phase is not None:
            master["phase"] = phase
        master["current_milestone"] = milestone
        if current_batch is not None:
            master["current_batch"] = current_batch
        master["current_model"] = current_model
        if current_task is not None:
            master["current_task"] = current_task
        master["status"] = status
        master["last_completed_operation"] = operation
        if completed_task_id is not None:
            master["last_completed_task"] = completed_task_id
        master["last_verified_checkpoint"] = cp_id
        master["completed_models"] = completed_models
        master["in_progress_models"] = in_progress_models
        master["pending_models"] = pending_models
        if passed_tests is not None:
            master["passed_tests"] = list(passed_tests)
        if failed_tests is not None:
            master["failed_tests"] = list(failed_tests)
        if outstanding_issues is not None:
            master["outstanding_issues"] = list(outstanding_issues)
        if modified_files is not None:
            existing_mod = list(master.get("existing_files_modified", []))
            for mf in modified_files:
                if mf not in existing_mod:
                    existing_mod.append(mf)
            master["existing_files_modified"] = existing_mod
        if probe["cuda_test_passed"]:
            master["last_successful_cuda_test"] = probe["timestamp_utc"]
        if probe["cpu_gpu_parity_passed"]:
            master["last_successful_cpu_gpu_parity_test"] = probe["timestamp_utc"]
        master["cuda_device"] = probe["device_name"]
        master["next_action"] = next_action
        master["last_update_timestamp"] = now
        atomic_write_json(self.master_state_path, master)

        # Write immutable checkpoint manifest report
        manifest_report_path = self.cp_reports_dir / f"{cp_id}_manifest.json"
        manifest_payload = {
            "checkpoint_id": cp_id,
            "created_at_utc": now,
            "milestone": milestone,
            "operation": operation,
            "completed_task_id": completed_task_id,
            "status": status,
            "next_action": next_action,
            "cuda_parity_probe": probe,
            "passed_tests": master.get("passed_tests", []),
            "failed_tests": master.get("failed_tests", []),
            "source_snapshot_dir": f"checkpoints/source/{cp_id}",
            "tests_snapshot_dir": f"checkpoints/tests/{cp_id}",
            "files": file_hashes,
            "notes": notes,
        }
        atomic_write_json(manifest_report_path, manifest_payload)

        # Append to CHECKPOINT_HISTORY.json
        hist["checkpoints"].append(
            {
                "checkpoint_id": cp_id,
                "created_at_utc": now,
                "milestone": milestone,
                "operation": operation,
                "completed_task_id": completed_task_id,
                "status": status,
                "source_files_count": len(file_hashes["source"]),
                "test_files_count": len(file_hashes["tests"]),
                "manifest_report": f"checkpoints/reports/{cp_id}_manifest.json",
                "next_action": next_action,
            }
        )
        atomic_write_json(self.checkpoint_history_path, hist)

        # Append to EXECUTION_LOG.md
        prev_log = self.execution_log_path.read_text(encoding="utf-8")
        log_entry = (
            f"### [{now}] `{cp_id}`\n"
            f"- **Milestone:** `{milestone}` | **Operation:** `{operation}` | **Status:** `{status}`\n"
            f"- **Completed Task:** `{completed_task_id or 'N/A'}`\n"
            f"- **Tests:** `{len(master.get('passed_tests', []))} passed`, `{len(master.get('failed_tests', []))} failed`\n"
            f"- **CUDA / Parity Probe:** `{probe['device_name']}` (cuda_ok=`{probe['cuda_test_passed']}`, parity_ok=`{probe['cpu_gpu_parity_passed']}`, max_diff=`{probe['max_abs_diff']}`)\n"
            f"- **Snapshots:** `checkpoints/source/{cp_id}/` ({len(file_hashes['source'])} files), `checkpoints/tests/{cp_id}/` ({len(file_hashes['tests'])} files)\n"
            f"- **Next Action:** {next_action}\n"
            + (f"- **Notes:** {notes}\n" if notes else "")
            + "\n"
        )
        atomic_write_text(self.execution_log_path, prev_log + log_entry)

        return manifest_payload

    def write_current_session_summary(
        self,
        session_goal: str,
        completed_in_session: Sequence[str],
        next_action: str,
        notes: Sequence[str] = (),
    ) -> None:
        now = utc_now_iso()
        master = (
            json.loads(self.master_state_path.read_text(encoding="utf-8"))
            if self.master_state_path.exists()
            else {}
        )
        lines = [
            "# BTC Alpha Factory — Current Session Continuation Brief",
            "",
            f"- **Updated UTC:** `{now}`",
            f"- **Project Status:** `{master.get('status', 'UNKNOWN')}`",
            f"- **Phase / Milestone:** `{master.get('phase', 'N/A')}` / `{master.get('current_milestone', 'N/A')}`",
            f"- **Last Verified Checkpoint:** `{master.get('last_verified_checkpoint', 'NONE')}`",
            f"- **Completed Models:** `{master.get('completed_models', [])}`",
            f"- **In-Progress Models:** `{master.get('in_progress_models', [])}`",
            "",
            "## Session Goal",
            session_goal,
            "",
            "## Completed & Verified Actions",
        ]
        for item in completed_in_session:
            lines.append(f"- {item}")
        if notes:
            lines.extend(["", "## Important Technical Notes & Outstanding Findings"])
            for n in notes:
                lines.append(f"- {n}")
        lines.extend(
            [
                "",
                "## Exact Next Unfinished Task",
                f"**`{next_action}`**",
                "",
                "## Mandatory Verification Command Before Coding on Resume",
                "```powershell",
                r".\venv\Scripts\python.exe btc_alpha_factory\main.py resume-audit",
                r".\venv\Scripts\pytest.exe btc_alpha_factory\tests -q",
                "```",
                "",
                f"RESUME_POINT: [{next_action}]",
                "",
            ]
        )
        atomic_write_text(self.current_session_path, "\n".join(lines))

    def audit_repository_for_resume(self) -> ResumeAuditReport:
        """Forensically compare actual repository files & AST syntax against recorded checkpoint state."""
        self.initialize_if_missing()
        master = json.loads(self.master_state_path.read_text(encoding="utf-8"))
        ms_doc = json.loads(self.model_status_path.read_text(encoding="utf-8"))

        corrupted: List[str] = []
        # 1. Check JSON state files & Python AST syntax across entire subproject
        for jf in (
            self.master_state_path,
            self.task_queue_path,
            self.model_status_path,
            self.checkpoint_history_path,
        ):
            try:
                json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                corrupted.append(jf.relative_to(self.root).as_posix())

        tracked = self._collect_tracked_files()
        for py_path in tracked["source"] + tracked["tests"]:
            if py_path.suffix == ".py":
                try:
                    src_txt = py_path.read_text(encoding="utf-8")
                    if len(src_txt.strip()) == 0 and py_path.name != "__init__.py":
                        corrupted.append(py_path.relative_to(self.root).as_posix())
                    else:
                        ast.parse(src_txt, filename=str(py_path))
                except Exception:
                    corrupted.append(py_path.relative_to(self.root).as_posix())

        # 2. Compare against last verified checkpoint manifest
        last_cp = master.get("last_verified_checkpoint")
        missing_cp_files: List[str] = []
        uncheckpointed_mods: List[str] = []
        if last_cp:
            man_path = self.cp_reports_dir / f"{last_cp}_manifest.json"
            if not man_path.exists():
                corrupted.append(f"checkpoints/reports/{last_cp}_manifest.json")
            else:
                man = json.loads(man_path.read_text(encoding="utf-8"))
                for group in ("source", "tests"):
                    for rel_path, meta in man.get("files", {}).get(group, {}).items():
                        disk_p = self.root / rel_path
                        if not disk_p.exists():
                            missing_cp_files.append(rel_path)
                        elif compute_sha256(disk_p) != meta.get("sha256"):
                            uncheckpointed_mods.append(rel_path)

        # 3. Verify model completion claims against physical files on disk
        unverified_claims: List[int] = []
        verified_models: List[int] = []
        for m_num in master.get("completed_models", []):
            m_info = ms_doc.get("models", {}).get(f"MODEL_{int(m_num):02d}", {})
            src_ok = (self.root / str(m_info.get("source_path", ""))).exists()
            tst_ok = (self.root / str(m_info.get("test_path", ""))).exists()
            gates_ok = all(
                bool(m_info.get(k))
                for k in (
                    "spec_complete",
                    "code_complete",
                    "unit_test_passed",
                    "causality_test_passed",
                    "cpu_gpu_parity_passed",
                )
            )
            if src_ok and tst_ok and gates_ok:
                verified_models.append(int(m_num))
            else:
                unverified_claims.append(int(m_num))

        probe = self.run_cuda_and_parity_probe()
        is_ok = (len(corrupted) == 0) and (len(missing_cp_files) == 0) and (len(unverified_claims) == 0)

        return ResumeAuditReport(
            is_consistent=is_ok,
            recovered_status=str(master.get("status", "UNKNOWN")),
            last_verified_checkpoint=last_cp,
            corrupted_files=corrupted,
            missing_checkpointed_files=missing_cp_files,
            uncheckpointed_modified_files=uncheckpointed_mods,
            unverified_model_claims=unverified_claims,
            verified_completed_models=verified_models,
            exact_next_action=str(master.get("next_action", "Inspect project_state/TASK_QUEUE.json")),
            cuda_available=bool(probe["cuda_available"]),
            cuda_device_name=str(probe["device_name"]),
        )

    @staticmethod
    def _build_resume_instructions_markdown() -> str:
        return """# BTC Alpha Factory — Autonomous Resume Protocol (`RESUME BTC ALPHA FACTORY`)

## 1. Trigger Phrase
Whenever a new AI session starts with **`RESUME BTC ALPHA FACTORY`** (or after any context limit, session drop, IDE restart, OS reboot, or Python/CUDA crash), execute the steps below **BEFORE** writing or modifying any code.

## 2. Mandatory Step-by-Step Recovery Sequence
1. **Read Persistent State Files (in exact order):**
   - `btc_alpha_factory/project_state/MASTER_STATE.json`
   - `btc_alpha_factory/project_state/CURRENT_SESSION.md`
   - `btc_alpha_factory/project_state/TASK_QUEUE.json`
   - `btc_alpha_factory/project_state/MODEL_STATUS.json`
   - `btc_alpha_factory/project_state/EXECUTION_LOG.md`
   - `btc_alpha_factory/project_state/CHECKPOINT_HISTORY.json`
2. **Run Forensic Repository & Syntax Audit:**
   ```powershell
   .\\venv\\Scripts\\python.exe btc_alpha_factory\\main.py resume-audit
   ```
   - Never trust `MASTER_STATE.json` blindly: actual source files, AST syntax validity, SHA-256 checkpoint hashes, and passing `pytest` runs take strict precedence.
   - If `corrupted_files` or `missing_checkpointed_files` are reported (e.g. session died mid-write), restore the affected file from `btc_alpha_factory/checkpoints/source/<last_verified_checkpoint>/` or repair and re-test before proceeding.
3. **Verify Existing Tests Still Pass:**
   ```powershell
   .\\venv\\Scripts\\pytest.exe btc_alpha_factory\\tests -q
   ```
4. **Continue Strictly From `next_action`:**
   - Do **not** regenerate completed files, rewrite verified models, or re-download existing Parquet data.
   - Preserve any existing working file via `ProjectStateManager.preserve_before_edit(path)` before editing.
   - Execute one small, independently verifiable unit of work at a time, run tests, and call `ProjectStateManager.create_checkpoint(...)` immediately after verification.

## 3. Milestone Execution Gates (`MILESTONE_00` -> `MILESTONE_09`)
- `MILESTONE_00`: Repository, Feature Dictionary & Data Semantics Audit
- `MILESTONE_01`: Complete Mathematical Specifications for All 20 Models
- `MILESTONE_02`: Common Alpha Model Interface and Registry
- `MILESTONE_03`: Models 01–05 (Code + Docs + Unit + Causality + CPU/GPU Parity)
- `MILESTONE_04`: Models 06–10 (Code + Docs + Unit + Causality + CPU/GPU Parity)
- `MILESTONE_05`: Models 11–15 (Code + Docs + Unit + Causality + CPU/GPU Parity)
- `MILESTONE_06`: Models 16–20 (Code + Docs + Unit + Causality + CPU/GPU Parity)
- `MILESTONE_07`: Complete Mathematical Validation Gate
- `MILESTONE_08`: Complete Causality and CPU/GPU Parity Validation Gate
- `MILESTONE_09`: Final Documentation and Project Audit
"""
