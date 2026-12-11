# BTC Alpha Factory — Autonomous Resume Protocol (`RESUME BTC ALPHA FACTORY`)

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
   .\venv\Scripts\python.exe btc_alpha_factory\main.py resume-audit
   ```
   - Never trust `MASTER_STATE.json` blindly: actual source files, AST syntax validity, SHA-256 checkpoint hashes, and passing `pytest` runs take strict precedence.
   - If `corrupted_files` or `missing_checkpointed_files` are reported (e.g. session died mid-write), restore the affected file from `btc_alpha_factory/checkpoints/source/<last_verified_checkpoint>/` or repair and re-test before proceeding.
3. **Verify Existing Tests Still Pass:**
   ```powershell
   .\venv\Scripts\pytest.exe btc_alpha_factory\tests -q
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
