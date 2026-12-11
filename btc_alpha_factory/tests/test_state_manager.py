"""Unit tests for `src/state_manager.py` persistent checkpoint & forensic resume protocol."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.state_manager import ProjectStateManager


def _seed_mini_repo(tmp_path: Path) -> ProjectStateManager:
    (tmp_path / "src").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tests").mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.py").write_text("SYMBOL = 'BTCUSDT'\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("def run():\n    return True\n", encoding="utf-8")
    (tmp_path / "src" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "tests" / "test_dummy.py").write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")
    mgr = ProjectStateManager(project_root=tmp_path)
    mgr.initialize_if_missing()
    return mgr


def test_all_seven_state_files_and_atomic_checkpoint_created(tmp_path: Path) -> None:
    mgr = _seed_mini_repo(tmp_path)
    expected_state_files = [
        mgr.master_state_path,
        mgr.execution_log_path,
        mgr.task_queue_path,
        mgr.model_status_path,
        mgr.checkpoint_history_path,
        mgr.current_session_path,
        mgr.resume_instructions_path,
    ]
    for f in expected_state_files:
        assert f.exists(), f"Missing mandatory state file: {f}"

    backup = mgr.preserve_before_edit(tmp_path / "config.py", reason="unit_test")
    assert backup is not None and backup.exists()

    cp = mgr.create_checkpoint(
        checkpoint_tag="UNIT_TEST_CP",
        operation="TEST_OP",
        milestone="MILESTONE_00",
        completed_task_id="M00_T01_REPO_INSPECTION",
        next_action="Proceed to M00_T02_FEATURE_DICTIONARY",
        status="READY_TO_RESUME",
        passed_tests=["test_ok"],
    )
    cp_id = cp["checkpoint_id"]
    assert (mgr.cp_source_dir / cp_id / "config.py").exists()
    assert (mgr.cp_tests_dir / cp_id / "tests" / "test_dummy.py").exists()
    assert (mgr.cp_reports_dir / f"{cp_id}_manifest.json").exists()

    rep = mgr.audit_repository_for_resume()
    assert rep.is_consistent is True
    assert rep.last_verified_checkpoint == cp_id
    assert rep.corrupted_files == []
    assert rep.uncheckpointed_modified_files == []


def test_partial_model_is_never_marked_complete_and_corruption_is_caught(tmp_path: Path) -> None:
    mgr = _seed_mini_repo(tmp_path)

    # Simulate partial MODEL_01 (code exists, unit test passed, but causality & parity NOT passed!)
    (tmp_path / "src" / "models").mkdir(parents=True, exist_ok=True)
    (tmp_path / "src" / "models" / "model_01.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_model_01.py").write_text("def test_m1():\n    assert True\n", encoding="utf-8")

    ms = json.loads(mgr.model_status_path.read_text(encoding="utf-8"))
    ms["models"]["MODEL_01"]["spec_complete"] = True
    ms["models"]["MODEL_01"]["code_complete"] = True
    ms["models"]["MODEL_01"]["unit_test_passed"] = True
    ms["models"]["MODEL_01"]["causality_test_passed"] = False  # Missing gate!
    ms["models"]["MODEL_01"]["cpu_gpu_parity_passed"] = False
    mgr.model_status_path.write_text(json.dumps(ms, indent=2), encoding="utf-8")

    mgr.create_checkpoint(
        checkpoint_tag="PARTIAL_M01",
        operation="M01_UNIT_ONLY",
        milestone="MILESTONE_03",
        completed_task_id=None,
        next_action="Run MODEL_01 causality and GPU parity tests",
    )
    master = json.loads(mgr.master_state_path.read_text(encoding="utf-8"))
    assert 1 not in master["completed_models"]
    assert 1 in master["in_progress_models"]

    # Now simulate an interrupted/corrupted Python write on disk and verify audit catches it!
    (tmp_path / "src" / "models" / "model_01.py").write_text("def broken_func(:\n", encoding="utf-8")
    audit = mgr.audit_repository_for_resume()
    assert audit.is_consistent is False
    assert "src/models/model_01.py" in audit.corrupted_files
    assert "src/models/model_01.py" in audit.uncheckpointed_modified_files
