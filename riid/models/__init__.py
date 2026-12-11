# Copyright 2021 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS,
# the U.S. Government retains certain rights in this software.
"""This module contains PyRIID models.

Requires the optional `models` dependencies: `pip install "riid[models]"`.
"""
from riid._optional import require_models_extra

require_models_extra("`riid.models`")

from riid.models.bayes import PoissonBayesClassifier  # noqa: E402
from riid.models.neural_nets import LabelProportionEstimator, MLPClassifier  # noqa: E402
from riid.models.neural_nets.arad import ARADLatentPredictor, ARADv1, ARADv2  # noqa: E402

__all__ = ["PoissonBayesClassifier", "LabelProportionEstimator", "MLPClassifier",
           "ARADLatentPredictor", "ARADv1", "ARADv2"]
