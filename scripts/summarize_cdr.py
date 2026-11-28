#!/usr/bin/env python3
"""Summarize CDR results across training seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amortized_pinn.legacy_cdr_meta_experiments import (
    load_and_summarize_legacy_cdr_meta_results,
)


def main() -> None:
    """Load one or more unit files and atomically create a summary."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    summary = load_and_summarize_legacy_cdr_meta_results(arguments.input, arguments.output)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "protocol": summary["protocol"],
                "unit_count": summary["unit_count"],
                "output": str(arguments.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
