"""CLI used through `docker compose exec` to control one container's fault file."""

from __future__ import annotations

import argparse
import json

from .faults import ALLOWED_FAULT_TYPES, FaultController, MAX_DURATION_SECONDS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Control a container-local ClinWeave fault")
    subparsers = parser.add_subparsers(dest="command", required=True)

    activate = subparsers.add_parser("activate")
    activate.add_argument("--fault-type", choices=sorted(ALLOWED_FAULT_TYPES), required=True)
    activate.add_argument("--severity", type=float, required=True)
    activate.add_argument("--duration-seconds", type=float, required=True)
    subparsers.add_parser("clear")
    subparsers.add_parser("show")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    controller = FaultController()
    if args.command == "activate":
        config = controller.activate(args.fault_type, args.severity, args.duration_seconds)
        print(json.dumps(config.__dict__, sort_keys=True))
    elif args.command == "clear":
        controller.clear()
        print("cleared")
    else:
        config = controller.active()
        print(json.dumps(config.__dict__, sort_keys=True) if config else "null")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
