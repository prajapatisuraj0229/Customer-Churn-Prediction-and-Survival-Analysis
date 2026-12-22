"""SHA-256 integrity manifest for locally trained model artifacts.

Prevents loading tampered or untrusted serialized files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import joblib


MANIFEST_FILENAME = "artifact_manifest.json"


def compute_sha256(filepath: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(artifacts_dir: Path, tracked_files: Dict[str, Path]) -> Path:
    """Write SHA-256 checksums for all tracked artifacts."""
    manifest = {
        name: {
            "filename": path.name,
            "sha256": compute_sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in tracked_files.items()
        if path.exists()
    }
    manifest_path = artifacts_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def verify_and_load_joblib(artifacts_dir: Path, artifact_key: str):
    """Verify SHA-256 hash against the manifest before deserializing an artifact."""
    manifest_path = artifacts_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Artifact manifest not found at {manifest_path}. Run training pipeline first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if artifact_key not in manifest:
        raise KeyError(f"Artifact '{artifact_key}' is not registered in manifest.")

    entry = manifest[artifact_key]
    artifact_path = (artifacts_dir / entry["filename"]).resolve()
    # Guard against path traversal
    if artifacts_dir.resolve() not in artifact_path.parents:
        raise ValueError(f"Unsafe artifact path detected: {artifact_path}")
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact file missing: {artifact_path}")

    actual_hash = compute_sha256(artifact_path)
    if actual_hash != entry["sha256"]:
        raise RuntimeError(
            f"Integrity check failed for '{artifact_key}': expected {entry['sha256']}, got {actual_hash}."
        )
    return joblib.load(artifact_path)
