"""Pre-trained AI models.

Note:
    Disclaimer notice on model methodology

    This software package provides surrogate models exclusively for R&D
    purpose. The provided models have been built entirely on Machine Learning
    (ML) techniques, such as regression, Random Forests, and unsupervised
    K-Means clustering.

    The user shall be aware of the following:

    1. Approximation, not simulation: The outputs are statistical predictions
       derived from training data patterns, not first-principles physical
       calculations.

    2. Data dependency: The model's accuracy is inherently linked to the
       quality and range of the data used during training.

    3. Extrapolation risk: Most ML models, and especially tree-based models
       like Random Forests, generally cannot extrapolate beyond the boundaries
       of their training data. Inputs outside the original training range may
       yield unreliable or clipped results.

    4. Human oversight: Users are advised to apply domain expertise when
       interpreting results and to question the ML predictions. Users shall not
       use this tool as the sole basis for safety-critical decisions without
       independent verification. The authors do not assume and hereby disclaim
       any liability to any party for any loss, damage, or disruption caused by
       employing this software package.

"""

import importlib.metadata

from ._beyond_stoner_wohlfarth_fixed_angle import (
    Hc_Mr_BHmax_from_Ms_A_K1,
    Hc_Mr_BHmax_from_Ms_A_K1_metadata,
    Ms_A_K1_from_Hc_Mr_BHmax,
    is_hard_magnet_from_Ms_A_K1,
    is_hard_magnet_from_Ms_A_K1_metadata,
)

__version__ = importlib.metadata.version(__package__)

__all__ = [
    "Hc_Mr_BHmax_from_Ms_A_K1",
    "Hc_Mr_BHmax_from_Ms_A_K1_metadata",
    "Ms_A_K1_from_Hc_Mr_BHmax",
    "is_hard_magnet_from_Ms_A_K1",
    "is_hard_magnet_from_Ms_A_K1_metadata",
]
