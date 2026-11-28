#!/usr/bin/env python3
"""Validate and cache the prospective CCP reference bank before training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amortized_pinn.ccp_experiments import (
    load_ccp_config,
    prepare_ccp_reference_artifacts,
)


def _parser() -> argparse.ArgumentParser:
    """Build the explicit reference-preparation parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="experiment output directory; immutable caches live below it",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the predeclared primary validation, then cache all 12 cells."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        config = load_ccp_config(arguments.config.resolve())
        if not config.reference.validation_required:
            raise ValueError(
                "The prepare CLI is for a validation-required config; smoke runs build "
                "their reduced bank directly"
            )
        cache_directory = arguments.output.resolve() / ".ccp_reference_cache"
        manifest, bank = prepare_ccp_reference_artifacts(config, cache_directory)
        print(
            json.dumps(
                {
                    "status": "complete",
                    "validation_manifest_sha256": manifest["manifest_sha256"],
                    "reference_bank_sha256": bank.bank_sha256,
                    "cell_indices": bank.cell_indices.tolist(),
                    "omitted_cell_indices": list(bank.omitted_cell_indices),
                    "cache_directory": str(cache_directory),
                },
                sort_keys=True,
                allow_nan=False,
            )
        )
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
