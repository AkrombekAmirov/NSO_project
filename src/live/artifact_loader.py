"""Read-Only SHA-256 Verified Hot-Loader for `btc_alpha_factory/results/leaderboard.json` (`src/live/artifact_loader.py`).

Enforces strict process isolation between Process A (`btc_alpha_factory`) and Process B (`src/live/engine_daemon.py`):
- Validates `schema_version == "2.0.0"` and SHA-256 digests of every referenced HMM, Meta-Model, and PSI file.
- If `leaderboard.json` is missing, malformed, or ANY weight file is tampered with, rejects the update,
  records an Uzbek audit alert, and safely falls back to the last known good artifact without crashing the daemon.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "btc_alpha_factory" / "results"
DEFAULT_LEADERBOARD_PATH = DEFAULT_RESULTS_DIR / "leaderboard.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


@dataclass(frozen=True)
class LoadedLeaderboard:
    schema_version: str
    generated_at_utc: str
    promoted_sleeves: List[Dict[str, Any]]
    leaderboard_sha256: str
    source_path: Path


class ArtifactLoader:
    """SHA-256 verified read-only hot-loader for promoted Order Flow sleeves."""

    def __init__(
        self,
        leaderboard_path: Path | None = None,
        on_alert: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.leaderboard_path = leaderboard_path or DEFAULT_LEADERBOARD_PATH
        self.results_dir = self.leaderboard_path.parent
        self.on_alert = on_alert
        self._last_good: Optional[LoadedLeaderboard] = None
        self._last_error: Optional[str] = None

    @property
    def last_good(self) -> Optional[LoadedLeaderboard]:
        return self._last_good

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _emit_alert(self, msg_uz: str) -> None:
        self._last_error = msg_uz
        if self.on_alert is not None:
            try:
                self.on_alert(msg_uz)
            except Exception:
                pass

    def _verify_sleeve_artifacts(self, sleeve: Dict[str, Any]) -> None:
        arts = sleeve.get("artifacts", {})
        if not isinstance(arts, dict):
            raise ValueError(f"Sleeve {sleeve.get('sa_id')} missing 'artifacts' object.")

        checks = (
            ("hmm_weights_path", "hmm_weights_sha256"),
            ("meta_weights_path", "meta_weights_sha256"),
            ("psi_baseline_path", "psi_baseline_sha256"),
        )
        for path_key, hash_key in checks:
            rel_p = arts.get(path_key)
            exp_hash = arts.get(hash_key)
            if not rel_p or not exp_hash:
                raise ValueError(f"Sleeve {sleeve.get('sa_id')} missing {path_key} or {hash_key}.")
            full_p = (self.results_dir / str(rel_p)).resolve()
            if not full_p.exists():
                raise FileNotFoundError(f"Artifact file missing: {rel_p}")
            actual_hash = _sha256_file(full_p)
            if actual_hash != str(exp_hash).strip().lower():
                raise ValueError(
                    f"SHA-256 mismatch on {rel_p}: expected {str(exp_hash)[:12]}..., got {actual_hash[:12]}..."
                )

    def poll_and_load(self) -> Optional[LoadedLeaderboard]:
        """Poll `leaderboard.json`, verify schema + all SHA-256 digests, and return verified snapshot or last good."""
        if not self.leaderboard_path.exists():
            return self._last_good

        try:
            lb_sha = _sha256_file(self.leaderboard_path)
            if self._last_good is not None and self._last_good.leaderboard_sha256 == lb_sha:
                # Re-verify referenced artifact files haven't been tampered with on disk
                for sl in self._last_good.promoted_sleeves:
                    self._verify_sleeve_artifacts(sl)
                self._last_error = None
                return self._last_good

            raw = json.loads(self.leaderboard_path.read_text(encoding="utf-8"))
            schema_ver = str(raw.get("schema_version", ""))
            if schema_ver != "2.0.0":
                raise ValueError(f"Unsupported leaderboard schema_version='{schema_ver}' (expected '2.0.0').")

            sleeves = raw.get("promoted_sleeves", [])
            if not isinstance(sleeves, list):
                raise ValueError("'promoted_sleeves' must be a JSON list.")

            for sl in sleeves:
                self._verify_sleeve_artifacts(sl)

            loaded = LoadedLeaderboard(
                schema_version=schema_ver,
                generated_at_utc=str(raw.get("generated_at_utc", "")),
                promoted_sleeves=sleeves,
                leaderboard_sha256=lb_sha,
                source_path=self.leaderboard_path,
            )
            self._last_good = loaded
            self._last_error = None
            return loaded
        except Exception as exc:
            self._emit_alert(
                f"ARTIFAKT XAVFSIZLIK BLOKI: leaderboard.json yoki model vaznlari buzilgan ({exc}). "
                "Oldingi xavfsiz holat saqlab qolindi."
            )
            return self._last_good
