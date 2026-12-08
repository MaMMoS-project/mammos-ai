"""Functions to predict properties related to hysteresis loops.

Each model lives in its own module in this subpackage. The public functions
below look up the requested model in ``_REGISTRY`` and call it. To add a
new model, write a new module that provides ``NAME``, ``CLASSIFY_METADATA``,
``PREDICT_METADATA``, ``is_hard_magnet`` and ``predict_extrinsic``, then add
it to ``_REGISTRY``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mammos_entity
    import mammos_units
    import numpy

import mammos_analysis
import mammos_entity as me

from . import (
    cube50_singlegrain_random_forest_v0_1,
    cube50_singlegrain_random_forest_v1_0,
    cube50_singlegrain_symbolic_regression_v1_0,
)
from ._common import prepare_Hc_Mr_BHmax, prepare_Ms_A_K1

_REGISTRY = {
    "cube50_singlegrain_random_forest_v0.1": cube50_singlegrain_random_forest_v0_1,
    "cube50_singlegrain_random_forest_v1.0": cube50_singlegrain_random_forest_v1_0,
    "cube50_singlegrain_symbolic_regression_v1.0": cube50_singlegrain_symbolic_regression_v1_0,
}


def _choose_model(model: str):
    """Find the model module registered under the given name.

    Args:
        model: Name of a registered model.

    Returns:
        The matching model module.

    Raises:
        ValueError: if ``model`` is not registered.
    """
    try:
        return _REGISTRY[model]
    except KeyError:
        raise ValueError(f"Unknown model {model}") from None


def is_hard_magnet_from_Ms_A_K1(
    Ms: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    A: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    K1: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    model: str = "cube50_singlegrain_random_forest_v1.0",
) -> bool | numpy.ndarray:
    r"""Classify material as soft or hard magnetic from micromagnetic parameters.

    This function classifies a magnetic material as either soft or hard magnetic
    based on its micromagnetic parameters spontaneous magnetization Ms, exchange
    stiffness constant A and uniaxial anisotropy constant K1.
    The shape of the input parameters needs to be the same. If single values are
    provided, a single classification is returned. If arrays are provided, a
    numpy array with the same shape is returned.

    The following models are available for the prediction:

    - ``cube50_singlegrain_random_forest_v1.0``: Random forest model trained on extended
      simulated data for single grain cubic particles with 50 nm edge length with
      the external field applied parallel to the anisotropy axis. These are both
      aligned along an edge of the cube. Further details on the training data
      can be found in the
      `training repository <https://github.com/MaMMoS-project/ML-models/tree/main/beyond-stoner-wohlfarth/single-grain-easy-axis-model>`_.
      Model files are downloaded from the
      `Hugging Face model repository <https://huggingface.co/mammos-project/mammos-ai-models>`_.

    - ``cube50_singlegrain_random_forest_v0.1``: Random forest model trained on
      simulated data for single grain cubic particles with 50 nm edge length with
      the external field applied parallel to the anisotropy axis. These are both
      aligned along an edge of the cube. This version uses separate
      classifiers to determine whether a sample is valid and, if valid, whether
      it is soft or hard magnetic. If the sample is invalid, the prediction will
      return NaN values. Further details on the training data can be found in the
      `training repository <https://github.com/MaMMoS-project/ML-models/tree/main/beyond-stoner-wohlfarth/single-grain-easy-axis-model>`_.
      Model files are downloaded from the
      `Hugging Face model repository <https://huggingface.co/mammos-project/mammos-ai-models>`_.

    Args:
        Ms: :entity:`SpontaneousMagnetization` or
            :entity:`SaturationMagnetization`.
            If no unit is provided, values are interpreted as 'A/m'.
        A: :entity:`ExchangeStiffnessConstant`.
            If no unit is provided, values are interpreted as 'J/m'.
        K1: First uniaxial magnetocrystalline anisotropy constant, defined by
            the uniaxial anisotropy energy density :math:`K_1 \sin^2(\theta)`,
            where :math:`\theta` is the angle between the anisotropy axis and
            the magnetization. Possible compatible entities are
            :entity:`MagnetocrystallineAnisotropyConstantK1` and
            :entity:`UniaxialAnisotropyConstant`, and internally the former will
            be used. If no unit is provided, values are interpreted as J/m^3.
        model: AI model used for the classification

    Returns:
        Classification as False (soft), True (hard), or NaN (invalid).
        Returns a boolean for scalar inputs, or a numpy array
        with the same shape as the input for array inputs.

    Examples:
        >>> import mammos_ai
        >>> import mammos_entity as me
        >>> mammos_ai.is_hard_magnet_from_Ms_A_K1(
        ...     me.Entity("SpontaneousMagnetization", 1e6),
        ...     me.Entity("ExchangeStiffnessConstant", 1e-12),
        ...     me.Entity("MagnetocrystallineAnisotropyConstantK1", 1e6),
        ... )
        array(True, dtype=object)
    """
    m = _choose_model(model)
    if not hasattr(m, "is_hard_magnet"):
        raise NotImplementedError(f"Model {model} cannot classify materials as hard or soft.")
    Ms_arr, A_arr, K1_arr = prepare_Ms_A_K1(Ms, A, K1)
    labels = m.is_hard_magnet(Ms_arr, A_arr, K1_arr)
    return labels


def is_hard_magnet_from_Ms_A_K1_metadata(
    model: str = "cube50_singlegrain_random_forest_v1.0",
) -> dict:
    """Get metadata for the specified classification model.

    Args:
       model: AI model used for the classification

    """
    m = _choose_model(model)
    if not hasattr(m, "CLASSIFY_METADATA"):
        raise NotImplementedError(f"Model {model} does not provide classification metadata.")
    return m.CLASSIFY_METADATA


def Hc_Mr_BHmax_from_Ms_A_K1(
    Ms: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    A: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    K1: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    model: str = "cube50_singlegrain_random_forest_v1.0",
) -> mammos_analysis.hysteresis.ExtrinsicProperties:
    r"""Predict Hc, Mr and BHmax from micromagnetic properties Ms, A and K1.

    This function predicts extrinsic properties coercive field Hc, remanent
    magnetization Mr and maximum energy product BHmax given a set of micromagnetic
    material parameters.

    The following models are available for the prediction:

    - ``cube50_singlegrain_random_forest_v1.0``: Random forest model trained on extended
      simulated data for single grain cubic particles with 50 nm edge length with
      the external field applied parallel to the anisotropy axis. These are both
      aligned along an edge of the cube. Further details on the training data
      can be found in the
      `training repository <https://github.com/MaMMoS-project/ML-models/tree/main/beyond-stoner-wohlfarth/single-grain-easy-axis-model>`_.
      Model files are downloaded from the
      `Hugging Face model repository <https://huggingface.co/mammos-project/mammos-ai-models>`_.

    - ``cube50_singlegrain_symbolic_regression_v1.0``: Symbolic regression model consisting of three formulas trained
      for the prediction of hard-magnet properties. The training data were generated using micromagnetic simulations
      of an axis-aligned cubic particle with an edge length of 50 nm, accounting for isotropic exchange, Zeeman,
      demagnetization, and uniaxial magnetocrystalline anisotropy energy contributions. Both the uniaxial anisotropy
      axis and the applied magnetic field axis are aligned with the Cartesian z-axis. Further details on the training
      data can be found in the `training repository <https://github.com/MaMMoS-project/mammos-mm-surrogate-paper>`_
      and in the `publication <https://doi.org/10.48550/arXiv.2607.29249>`_.

      The following rescaling quantities are defined:

      * the anisotropy field:

        .. math::
          H_{\mathrm{A}} := \frac{2K_1}{\mu_0 M_{\mathrm{s}}},

      * the energy product scaling variable:

        .. math::
          BH_{\mathrm{s}} := \frac{\mu_0 M_{\mathrm{s}}^2}{4},

      * the hardness parameter

        .. math::
          \kappa := \sqrt{\frac{K_1}{\mu_0 M_{\mathrm{s}}^2}},

      * the exchange length:

        .. math::
          \ell_{\mathrm{ex}} := \sqrt{\frac{2 A}{\mu_0 M_{\mathrm{s}}^2}},

      * the reduced grain size:

        .. math::
          \tilde{L} := \frac{L}{\ell_{\mathrm{ex}}}.

      Then, the extrinsic properties are given as:

        .. math::
          H_\mathrm{c} = \left[\alpha - n\,\frac{\ln\tilde{L}}{\kappa}\right] H_\mathrm{A}, \\
          M_\mathrm{r} = \left(1 - \varepsilon_m \frac{\tilde{L}}{\kappa^4}\right) M_\mathrm{s}, \\
          BH_\mathrm{max} = \left(1 - \varepsilon_b \frac{\tilde{L}}{\kappa^4}\right)^{\!2} BH_{\mathrm{s}}, \\

      with fitted constants :math:`\alpha = 0.942`, :math:`n = 0.0921`,
      :math:`\varepsilon_m = 5.18 \times 10^{-5}`, and :math:`\varepsilon_b = 7.81 \times 10^{-5}`.



    - ``cube50_singlegrain_random_forest_v0.1``: Random forest model trained on
      simulated data for single grain cubic particles with 50 nm edge length with
      the external field applied parallel to the anisotropy axis. These are both
      aligned along an edge of the cube. This version uses separate
      classifiers to determine whether a sample is valid and, if valid, whether
      it is soft or hard magnetic. If the sample is invalid, the prediction will
      return NaN values. Further details on the training data can be found in the
      `training repository <https://github.com/MaMMoS-project/ML-models/tree/main/beyond-stoner-wohlfarth/single-grain-easy-axis-model>`_.
      Model files are downloaded from the
      `Hugging Face model repository <https://huggingface.co/mammos-project/mammos-ai-models>`_.

    Args:
        Ms: :entity:`SpontaneousMagnetization` or
            :entity:`SaturationMagnetization`.
            If no unit is provided, values are interpreted as 'A/m'.
        A: :entity:`ExchangeStiffnessConstant`.
            If no unit is provided, values are interpreted as 'J/m'.
        K1: First uniaxial magnetocrystalline anisotropy constant, defined by
            the uniaxial anisotropy energy density :math:`K_1 \sin^2(\theta)`,
            where :math:`\theta` is the angle between the anisotropy axis and
            the magnetization. Possible compatible entities are
            :entity:`MagnetocrystallineAnisotropyConstantK1` and
            :entity:`UniaxialAnisotropyConstant`, and internally the former will
            be used. If no unit is provided, values are interpreted as J/m^3.
        model: AI model used for the prediction

    Returns:
        An object containing extrinsic properties Hc, Mr, BHmax

    Examples:
        >>> import mammos_ai
        >>> import mammos_entity as me
        >>> mammos_ai.Hc_Mr_BHmax_from_Ms_A_K1(
        ...     me.Entity("SpontaneousMagnetization", 1e6),
        ...     me.Entity("ExchangeStiffnessConstant", 1e-12),
        ...     me.Entity("MagnetocrystallineAnisotropyConstantK1", 1e6),
        ... )
        ExtrinsicProperties(
            description='',
            Hc=Entity(ontology_label='CoercivityHcExternal', value=..., unit='A / m'),
            Mr=Entity(ontology_label='Remanence', value=..., unit='A / m'),
            BHmax=Entity(ontology_label='MaximumEnergyProduct', value=..., unit='J / m3'),
        )
    """
    # TODO: use paper DOI for model `cube_50_singlegrain_symbolic_regression_v1.0` when published.
    m = _choose_model(model)
    if not hasattr(m, "predict_extrinsic"):
        raise NotImplementedError(f"Model {model} cannot predict Hc, Mr or BHmax.")
    Ms_arr, A_arr, K1_arr = prepare_Ms_A_K1(Ms, A, K1)
    Hc_val, Mr_val, BHmax_val = m.predict_extrinsic(Ms_arr, A_arr, K1_arr)
    return mammos_analysis.hysteresis.ExtrinsicProperties(
        Hc=me.Entity("CoercivityHcExternal", Hc_val, "A/m"),
        Mr=me.Entity("Remanence", Mr_val, "A/m"),
        BHmax=me.Entity("MaximumEnergyProduct", BHmax_val, "J/m3"),
    )


def Hc_Mr_BHmax_from_Ms_A_K1_metadata(
    model: str = "cube50_singlegrain_random_forest_v1.0",
) -> dict:
    """Get metadata for the specified Hc, Mr, BHmax prediction model.

    Args:
       model: AI model used for the prediction

    """
    m = _choose_model(model)
    if not hasattr(m, "PREDICT_METADATA"):
        raise NotImplementedError(f"Model {model} does not provide Hc, Mr or BHmax prediction metadata.")
    return m.PREDICT_METADATA


def Ms_A_K1_from_Hc_Mr_BHmax(
    Hc: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    Mr: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    BHmax: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    model: str = "cube50_singlegrain_random_forest_v1.0",
) -> mammos_entity.EntityCollection:
    """Predict Ms, A and K1 from hysteresis properties Hc, Mr and BHmax.

    This function predicts the intrinsic properties spontaneous magnetization Ms,
    exchange stiffness constant A, and anisotropy constant K1 given a set of
    characteristic hysteresis parameters.

    This model is trained only on hard-magnet samples. Inputs outside
    its hard-magnet training-data range produce NaN values. Inputs within that
    range are evaluated under the assumption that they describe a hard magnet;
    the function does not classify them independently.

    The following models are available for the prediction:

    - ``cube50_singlegrain_random_forest_v1.0``: Random forest model trained on
      the hard-magnet subset of extended simulated data for single grain cubic
      particles with 50 nm edge length with the external field applied parallel
      to the anisotropy axis. These are both aligned along an edge of the cube.
      Further details on the training data can be found in the
      `training repository <https://github.com/MaMMoS-project/ML-models/tree/main/beyond-stoner-wohlfarth/inverse-single-grain-easy-axis-model>`_.
      Model files are downloaded from the
      `Hugging Face model repository <https://huggingface.co/mammos-project/mammos-ai-models>`_.

    Args:
        Hc: :entity:`CoercivityHcExternal`.
            If no unit is provided, values are interpreted as 'A/m'.
        Mr: :entity:`Remanence`.
            If no unit is provided, values are interpreted as 'A/m'.
        BHmax: :entity:`MaximumEnergyProduct`.
            If no unit is provided, values are interpreted as 'J/m^3'.
        model: AI model used for the prediction.

    Returns:
        An entity collection with intrinsic parameters

        - Ms :entity:`SpontaneousMagnetization`,
        - A :entity:`ExchangeStiffnessConstant`,
        - K1 :entity:`MagnetocrystallineAnisotropyConstantK1`.

    Examples:
        >>> import mammos_ai
        >>> import mammos_entity as me
        >>> dat = mammos_ai.Ms_A_K1_from_Hc_Mr_BHmax(
        ...     me.Entity("CoercivityHcExternal", 1e5, "A/m"),
        ...     me.Entity("Remanence", 1e6, "A/m"),
        ...     me.Entity("MaximumEnergyProduct", 200e3, "J/m^3"),
        ... )
        >>> dat  # doctest: +ELLIPSIS
        EntityCollection(
            description='',
            Ms=Entity(ontology_label='SpontaneousMagnetization', value=..., unit='A / m'),
            A=Entity(ontology_label='ExchangeStiffnessConstant', value=..., unit='J / m'),
            K1=Entity(ontology_label='MagnetocrystallineAnisotropyConstantK1', value=..., unit='J / m3'),
        )
    """
    m = _choose_model(model)
    if not hasattr(m, "predict_intrinsic"):
        raise NotImplementedError(f"Model {model} cannot predict Ms, A or K1.")
    Hc_arr, Mr_arr, BHmax_arr = prepare_Hc_Mr_BHmax(Hc, Mr, BHmax)
    Ms, A, K1 = m.predict_intrinsic(Hc_arr, Mr_arr, BHmax_arr)
    return me.EntityCollection(
        Ms=me.Entity("SpontaneousMagnetization", Ms, "A/m"),
        A=me.Entity("ExchangeStiffnessConstant", A, "J/m"),
        K1=me.Entity("MagnetocrystallineAnisotropyConstantK1", K1, "J/m3"),
    )
