# Copyright 2021 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS,
# the U.S. Government retains certain rights in this software.
"""This module provides utilities for handling optional dependencies."""
from importlib.util import find_spec

MODELS_EXTRA_PACKAGES = ("keras", "tensorflow")


def require_models_extra(feature: str = "This functionality"):
    """Raise an `ImportError` with an install hint if the `models` extra is missing.

    Args:
        feature: name of the feature requiring the extra, used in the error message
    """
    missing = [pkg for pkg in MODELS_EXTRA_PACKAGES if find_spec(pkg) is None]
    if missing:
        msg = (
            f"{feature} requires the optional `models` dependencies "
            f"(missing: {', '.join(missing)}). "
            "Install them with: pip install \"riid[models]\""
        )
        raise ImportError(msg)
