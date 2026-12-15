"""Unit tests for the chromatic Zernike primary beam (CAL-2.3)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CHARTS_DIR = REPO_ROOT / "charts" / "scripts"
if str(CHARTS_DIR) not in sys.path:
    sys.path.insert(0, str(CHARTS_DIR))

from primary_beam import (  # noqa: E402
    ZernikePrimaryBeamModel,
    charts_element_fwhm_deg,
    effective_beam_response_sq,
    eval_zernike_basis,
    super_gaussian_primary_beam,
)

def test_super_gaussian_and_zernike_primary_beam():
    """CAL-2.3: Super-Gaussian FWHMs and GAMBIT Zernike compression/interpolation."""
    we_345, wh_345 = charts_element_fwhm_deg(345.0)
    assert abs(float(we_345) - 101.0) < 0.2
    assert abs(float(wh_345) - 74.0) < 0.2

    # At zenith B_elem == 1.0; at half-FWHM along E/H axes B_elem ~ 0.5
    b0 = float(super_gaussian_primary_beam(0.0, 0.0, 345.0))
    assert abs(b0 - 1.0) < 1e-12
    l_half = math.sin(math.radians(float(we_345) * 0.5))
    m_half = math.sin(math.radians(float(wh_345) * 0.5))
    assert abs(float(super_gaussian_primary_beam(l_half, 0.0, 345.0)) - 0.5) < 1e-3
    assert abs(float(super_gaussian_primary_beam(0.0, m_half, 345.0)) - 0.5) < 1e-3
    assert float(super_gaussian_primary_beam(0.9, 0.9, 345.0)) == 0.0

    # Fit ZernikePrimaryBeamModel to chromatic super-Gaussian snapshots and test out-of-sample
    g1d = np.linspace(-0.75, 0.75, 19)
    ll, mm = np.meshgrid(g1d, g1d)
    disk = (ll * ll + mm * mm) <= 0.78 ** 2
    lp, mp = ll[disk], mm[disk]
    freqs_fit = np.linspace(300.0, 500.0, 11)
    y_fit = super_gaussian_primary_beam(lp[None, :], mp[None, :], freqs_fit[:, None])

    basis = eval_zernike_basis(lp, mp, max_n=4)
    assert basis.shape == (len(lp), 15)

    model = ZernikePrimaryBeamModel.fit(lp, mp, freqs_fit, y_fit, max_n=4)
    y_pred = model.evaluate(lp[None, :], mp[None, :], freqs_fit[:, None])
    rmse = float(np.sqrt(np.mean((y_pred - y_fit) ** 2)))
    assert rmse < 0.025, f"Zernike fit RMSE too large: {rmse}"

    reloaded = ZernikePrimaryBeamModel.from_dict(model.to_dict())
    y_mid = reloaded.evaluate(0.25, -0.30, 412.5)
    y_ref = super_gaussian_primary_beam(0.25, -0.30, 412.5)
    assert abs(float(y_mid - y_ref)) < 0.02

    # Synthetic 2x2 grid, 4 m spacing: off the phase centre the array factor must lower the
    # response below that of a single element.
    pos_2x2 = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [4.0, 4.0, 0.0]])
    eff = effective_beam_response_sq(0.0, 0.0, l_half, 0.0, np.array([345.0]), pos_enu=pos_2x2)
    assert float(eff[0]) < float(super_gaussian_primary_beam(l_half, 0.0, 345.0)) - 0.05

