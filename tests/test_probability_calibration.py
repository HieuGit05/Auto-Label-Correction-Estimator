"""Isotonic probability calibration, still used by the V5 error heads."""

import numpy as np

from alce.estimators.probability_calibration import fit_isotonic_calibration


def test_isotonic_calibration_is_monotone():
    calibration = fit_isotonic_calibration([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1])
    values = calibration(np.linspace(0, 1, 11))
    assert np.all(np.diff(values) >= 0)
