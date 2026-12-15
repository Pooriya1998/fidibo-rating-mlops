"""The rating model as ONE joblib file: the fitted Pipeline and its metadata, side by side.

A bundle is the dict {"pipeline": <fitted sklearn Pipeline>, "metadata": {...}}
written with joblib.dump. Nothing else travels with it.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import platform
import joblib

import sklearn
import numpy
import pandas

METADATA_KEYS = (
    "created_at", "python_version", "sklearn_version", "numpy_version", "pandas_version",
    "features", "target", "params", "metrics",
)


class IncompatibleEnvironmentError(RuntimeError):
    """The bundle was built with another scikit-learn major.minor than the running one."""


def build_metadata(features: list[str], target: str, params: dict, metrics: dict) -> dict:

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),

        "python_version": platform.python_version(),

        "sklearn_version": sklearn.__version__,

        "numpy_version": numpy.__version__,

        "pandas_version": pandas.__version__,

        "features": list(features),

        "target": target,

        "params": dict(params),

        "metrics": dict(metrics),
    }

    return metadata



def save_bundle(pipeline, metadata: dict, path: str | Path) -> Path:
    """Write {"pipeline": pipeline, "metadata": metadata} to ``path`` with joblib
    (creating the folder) and return the path."""

    bundle_path = Path(path)

    # Create the destination directory if it does not exist.
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    # Store both objects in a single compressed file.
    bundle = {
        "pipeline": pipeline,
        "metadata": metadata,
    }

    joblib.dump(bundle, bundle_path, compress=3)

    return bundle_path



def check_environment(metadata: dict) -> None:
    """Check that the bundle and current sklearn versions have the same major.minor."""

    bundle_version = metadata["sklearn_version"]
    current_version = sklearn.__version__

    bundle_major_minor = ".".join(bundle_version.split(".")[:2])
    current_major_minor = ".".join(current_version.split(".")[:2])

    if bundle_major_minor != current_major_minor:
        raise IncompatibleEnvironmentError(
            f"Incompatible scikit-learn version: "
            f"bundle requires {bundle_version}, "
            f"but current environment has {current_version}"
        )
    


def load_bundle(path: str | Path) -> dict:
    """Load a bundle and check its scikit-learn environment."""

    bundle = joblib.load(path)

    check_environment(bundle["metadata"])

    return bundle
