"""Fast tests for derived Fisher field artifact integrity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amortized_pinn.fisher_field_export import (
    FisherFieldArtifact,
    load_fisher_field_artifact,
    write_fisher_field_artifact,
)


def _artifact() -> FisherFieldArtifact:
    x = np.arange(256, dtype=np.float64) / 256.0
    t = np.arange(101, dtype=np.float64) / 100.0
    reference = np.zeros((101, 256, 2), dtype=np.float64)
    prediction = np.ones_like(reference) * 0.25
    absolute_error = np.abs(prediction - reference)
    return FisherFieldArtifact(
        x=x,
        t=t,
        reference=reference,
        prediction=prediction,
        absolute_error=absolute_error,
        manifest={
            "arm": "graph_m2",
            "checkpoint_step": 2400,
            "arrays": {
                "logical_sha256": ("placeholder replaced by writer-independent fixture validation")
            },
        },
    )


def test_artifact_rejects_incorrect_error() -> None:
    artifact = _artifact()
    wrong = artifact.absolute_error.copy()
    wrong[0, 0, 0] = 0.0
    with pytest.raises(ValueError, match="absolute_error"):
        FisherFieldArtifact(
            x=artifact.x,
            t=artifact.t,
            reference=artifact.reference,
            prediction=artifact.prediction,
            absolute_error=wrong,
            manifest=artifact.manifest,
        )


def test_writer_refuses_overwrite_and_loader_detects_manifest_hash(
    tmp_path: Path,
) -> None:
    artifact = _artifact()
    # The production replay supplies the logical hash.  Derive it once through
    # the written arrays for this isolated writer/loader test.
    from amortized_pinn.fisher_field_export import _logical_array_sha256

    artifact.manifest["arrays"]["logical_sha256"] = _logical_array_sha256(
        {
            "x": artifact.x,
            "t": artifact.t,
            "reference": artifact.reference,
            "prediction": artifact.prediction,
            "absolute_error": artifact.absolute_error,
        }
    )
    _, manifest_path = write_fisher_field_artifact(artifact, tmp_path / "field")
    loaded = load_fisher_field_artifact(manifest_path)
    assert np.array_equal(loaded.prediction, artifact.prediction)
    with pytest.raises(FileExistsError, match="overwrite"):
        write_fisher_field_artifact(artifact, tmp_path / "field")
