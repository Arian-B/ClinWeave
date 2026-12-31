"""Audit and create a controlled successor for the frozen model registry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path in (PROJECT_ROOT, SRC_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from clinweave.ml.model_registry import audit_registry_artifacts, create_successor_registry, load_and_verify_registry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("artifacts/model_registry/checkpoint-2-5C-frozen"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/model_registry/checkpoint-2-5C-successor"))
    parser.add_argument("--reason", default="Default-deny held-out inference and repository-safe final evaluation integration correction.")
    parser.add_argument("--corrected-revision", help="Optional externally recorded corrected revision; otherwise a deterministic working-tree digest is recorded.")
    parser.add_argument("--audit-only", action="store_true", help="Audit the original registry without creating a successor.")
    args = parser.parse_args()
    audit = audit_registry_artifacts(args.original)
    print(json.dumps({key: audit[key] for key in ("registry_path", "registry_sha256", "schema_version", "unique_artifact_count", "artifact_count_with_references", "mismatches")}, indent=2, sort_keys=True))
    if args.audit_only:
        return 0
    destination = create_successor_registry(
        args.original,
        args.output,
        correction_reason=args.reason,
        corrected_revision=args.corrected_revision,
    )
    verified = load_and_verify_registry(destination)
    print(f"successor registry: {destination}")
    print(f"verified schema: {verified['schema_version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
