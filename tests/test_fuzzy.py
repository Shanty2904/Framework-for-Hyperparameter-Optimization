"""
Unit tests for Mamdani Fuzzy Controller and Swarm Diversity Index (SDI).
"""

import numpy as np
import pytest

from src.fuzzy_controller import MamdaniFuzzyController, calculate_sdi


def test_sdi_bounds():
    lb = np.zeros(8)
    ub = np.ones(8)

    # Identical particles: SDI must be 0.0
    identical = np.full((20, 8), 0.5)
    sdi_zero = calculate_sdi(identical, lb, ub)
    assert np.isclose(sdi_zero, 0.0)

    # Maximum diversity: half at 0, half at 1
    extreme = np.vstack([np.zeros((10, 8)), np.ones((10, 8))])
    sdi_max = calculate_sdi(extreme, lb, ub)
    assert 0.0 <= sdi_max <= 1.0
    assert np.isclose(sdi_max, 0.5)  # Mean is 0.5, all points have diff 0.5

    # Random swarm in bounds
    rng = np.random.default_rng(42)
    random_pos = rng.uniform(0.0, 1.0, size=(40, 8))
    sdi_rand = calculate_sdi(random_pos, lb, ub)
    assert 0.0 <= sdi_rand <= 1.0


def test_fis_output_bounds():
    fis = MamdaniFuzzyController()
    test_points = [
        (0.0, 0.0), (0.1, 0.1), (0.5, 0.5), (0.9, 0.9), (1.0, 1.0),
        (0.1, 0.9), (0.9, 0.1), (0.0, 1.0), (1.0, 0.0)
    ]

    for sdi, nir in test_points:
        w, pm = fis.evaluate(sdi, nir)
        assert 0.20 <= w <= 0.90, f"w out of bounds for SDI={sdi}, NIR={nir}: {w}"
        assert 0.005 <= pm <= 0.20, f"Pm out of bounds for SDI={sdi}, NIR={nir}: {pm}"


def test_fis_monotonicity():
    """
    Checks key monotonicity properties from the 9 fuzzy rules:
    - As NIR increases (Early -> Late) at low or medium SDI, inertia w should decrease (non-increasing).
    - For Early NIR, as SDI increases (Low -> High), mutation Pm should decrease (non-increasing).
    """
    fis = MamdaniFuzzyController()

    # w decreasing over NIR
    w_early, _ = fis.evaluate(sdi=0.3, nir=0.1)
    w_mid, _ = fis.evaluate(sdi=0.3, nir=0.5)
    w_late, _ = fis.evaluate(sdi=0.3, nir=0.9)
    assert w_early >= w_mid >= w_late, f"Expected w to decrease over time: {w_early}, {w_mid}, {w_late}"

    # Pm decreasing over SDI during early search
    _, pm_low_sdi = fis.evaluate(sdi=0.1, nir=0.1)
    _, pm_high_sdi = fis.evaluate(sdi=0.9, nir=0.1)
    assert pm_low_sdi > pm_high_sdi, f"Expected higher mutation at low diversity: {pm_low_sdi} vs {pm_high_sdi}"
