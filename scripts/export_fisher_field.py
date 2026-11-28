#!/usr/bin/env python3
"""Export reference and predicted fields for the Fisher H1 case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amortized_pinn.fisher_field_export import (
    replay_locked_fisher_fields,
    write_fisher_field_artifact,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the strict replay and print the two created output paths."""

    arguments = _parser().parse_args(argv)
    artifact = replay_locked_fisher_fields(arguments.record, arguments.reference_cache)
    npz_path, manifest_path = write_fisher_field_artifact(
        artifact,
        arguments.output_prefix,
    )
    print(
        json.dumps(
            {
                "arm": artifact.manifest["arm"],
                "checkpoint_step": artifact.manifest["checkpoint_step"],
                "manifest": str(manifest_path),
                "npz": str(npz_path),
                "status": "complete",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
