"""Unit and optional private-data tests for ``aragorn.atomic.data.rprocess_builder``."""

from pathlib import Path

import numpy as np
import pytest
from aragorn.atomic.data.rprocess_builder import load_rprocess_element, rebin_photoionization
from aragorn.atomic.element import (
    hydrogenic_photoionization,
    lotz_collisional_ionization,
)
from aragorn.constants import C_LIGHT, EV_TO_ERG, H_PLANCK, K_BOLTZ

_PRIVATE_KN_DIR = (
    Path.home()
    / "Library/CloudStorage/OneDrive-UniversityofCopenhagen/Projects/kilonovae/atomic_data"
)


def test_rebin_photoionization_conserves_integral_and_bb_rate() -> None:
    nu_0 = 11.03 * EV_TO_ERG / H_PLANCK
    freq = np.linspace(nu_0, 5.0 * nu_0, 20_000)
    sigma = 0.5e-18 * (nu_0 / freq) ** 3 + 20.0e-18 * np.exp(
        -0.5 * ((freq - 1.15 * nu_0) / (2.0e-4 * nu_0)) ** 2
    )

    re_freq, re_sig = rebin_photoionization(freq, sigma, n_points=400)
    assert re_freq.shape == (400,)
    assert np.isclose(np.trapezoid(re_sig, re_freq), np.trapezoid(sigma, freq), rtol=2.0e-3)

    t_rad = 5000.0

    def pi_rate(nu: np.ndarray, sig: np.ndarray) -> float:
        x = H_PLANCK * nu / (K_BOLTZ * t_rad)
        occ = np.exp(-x) / (-np.expm1(-x))
        return float((8.0 * np.pi / C_LIGHT**2) * np.trapezoid(sig * nu**2 * occ, nu))

    assert np.isclose(pi_rate(re_freq, re_sig), pi_rate(freq, sigma), rtol=5.0e-3)


def test_hydrogenic_and_lotz_cross_sections() -> None:
    freq, sig = hydrogenic_photoionization(11.03, residual_charge=2.0, n_points=100)
    assert freq.shape == (100,) and sig[0] > sig[-1] > 0.0

    energy, ci_sig = lotz_collisional_ionization(11.03, n_points=80)
    assert energy.shape == (80,) and ci_sig[0] == 0.0 and np.max(ci_sig) > 0.0


@pytest.mark.skipif(
    not _PRIVATE_KN_DIR.is_dir(),
    reason="Requires local private kilonova atomic_data directory",
)
def test_live_strontium_and_yttrium_elements() -> None:
    sr = load_rprocess_element("Sr", _PRIVATE_KN_DIR, n_levels=24, n_pi_points=400)
    assert sr.stage_names == ("Sr I", "Sr II", "Sr III", "Sr IV", "Sr V")
    assert sr.stage_offsets == (0, 1, 25, 26, 27, 28)
    assert sr.lines.n_lines > 50
    assert sr.photoionization is not None and sr.photoionization.frequency_hz.shape == (24, 400)
    assert sr.collisional_ionization is not None and sr.summary is not None

    sr_res = load_rprocess_element(
        "Sr", _PRIVATE_KN_DIR, n_levels=24, n_pi_points=200, recombination_mode="adas_resolved"
    )
    assert len(sr_res.recombination_tails) == 2

    with pytest.warns(UserWarning, match="NPRNTI"):
        yt = load_rprocess_element("Y", _PRIVATE_KN_DIR, n_pi_points=300)
    assert yt.stage_names == ("Y I", "Y II", "Y III", "Y IV")
    assert yt.stage_offsets == (0, 1, 57, 58, 59)
    assert yt.photoionization is not None and yt.photoionization.frequency_hz.shape == (56, 300)
    assert yt.collisional_ionization is not None  # Lotz CI enabled by default
    assert len(yt.recombination_tables) == 6 and len(yt.recombination_tails) == 2
    for tail in yt.recombination_tails:
        assert tail.log10_alpha_resolved.shape[1] == 56
