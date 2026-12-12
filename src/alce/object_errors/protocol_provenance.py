"""Provenance of a locked V5 protocol: exact code commit, working-tree state and the SHA-256 of
every artifact the protocol depends on (heads, count baseline, scores, supervision tables,
configuration files). Recorded in models/v5/locked_protocol.json so a later run can verify
that it uses the same inputs."""

from __future__ import annotations

import subprocess
from pathlib import Path

from alce.configuration import resolve_path
from alce.object_errors.commands import file_sha256, git_commit

SCORED_SPLITS = ("estimator_val", "calibration")
CONFIGURATION_FILES = (
    "v5/aggregation.yaml",
    "v5/workflow.yaml",
    "v5/targets.yaml",
    "v5/heads.yaml",
    "cost_profiles.yaml",
)


def working_tree_changes(paths: tuple[str, ...] = ("src", "configs")) -> list[str]:
    """Uncommitted changes under the given paths (empty: the commit is the exact code)."""
    try:
        output = subprocess.run(
            ["git", "status", "--porcelain", "--", *paths],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return ["git status unavailable"]
    return [line for line in output.splitlines() if line.strip()]


def _hashes(paths: list[Path], root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_sha256(path) for path in paths if path.is_file()
    }


def protocol_artifacts(selected_heads: dict, extra: list[Path] | None = None) -> dict:
    """SHA-256 per artifact, keyed by path relative to its configured root."""
    models = resolve_path("models")
    data = resolve_path("data")
    configs = Path(__file__).resolve().parents[3] / "configs"
    heads = models / "v5" / "heads"
    model_files = [
        heads / f"object_error_head_{selected_heads['object_error_head']}.joblib",
        heads / f"candidate_head_{selected_heads['candidate_head']}.joblib",
        heads / f"region_head_{selected_heads['region_head']}.pt",
        models / "v5" / "p4" / "count_baseline_lightgbm.joblib",
    ]
    data_files = []
    for split in SCORED_SPLITS:
        data_files += sorted((data / "derived" / "v5" / "p4" / split).glob("*"))
        data_files += sorted((data / "derived" / "v5" / "error_supervision" / split).glob("*"))
    result = {
        "models": _hashes(model_files, models),
        "data": _hashes(data_files, data),
        "configs": _hashes([configs / name for name in CONFIGURATION_FILES], configs),
    }
    if extra:
        result["extra"] = {path.name: file_sha256(path) for path in extra if path.is_file()}
    return result


def provenance(selected_heads: dict, extra: list[Path] | None = None) -> dict:
    changes = working_tree_changes()
    return {
        "git_commit": git_commit(),
        "working_tree_clean": not changes,
        "uncommitted_changes": changes,
        "artifact_sha256": protocol_artifacts(selected_heads, extra),
    }
