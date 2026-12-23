"""Tier-1 foundation tests: float64 enforcement and CGS constants vs. Astropy."""

import astropy.constants as aconst
import astropy.units as u
import jax.numpy as jnp
import numpy as np

import aragorn
from aragorn import constants as c


def test_float64_enforced() -> None:
    arr = jnp.array([1.0, 1e-300, 1e41])
    assert arr.dtype == jnp.float64
    assert aragorn.__version__


def test_cgs_constants_match_astropy() -> None:
    checks = [
        (c.C_LIGHT, aconst.c.cgs.value),
        (c.H_PLANCK, aconst.h.cgs.value),
        (c.K_BOLTZ, aconst.k_B.cgs.value),
        (c.M_ELECTRON, aconst.m_e.cgs.value),
        (c.M_PROTON, aconst.m_p.cgs.value),
        (c.AMU, aconst.u.cgs.value),
        (c.E_CHARGE_ESU, aconst.e.esu.value),
        (c.SIGMA_SB, aconst.sigma_sb.cgs.value),
        (c.SIGMA_THOMSON, aconst.sigma_T.cgs.value),
        (c.EV_TO_ERG, (1.0 * u.eV).to_value(u.erg)),
        (c.M_SUN, aconst.M_sun.cgs.value),
        (c.L_SUN, aconst.L_sun.cgs.value),
        (c.PC_TO_CM, aconst.pc.cgs.value),
    ]
    for ours, ref in checks:
        assert isinstance(ours, float)
        assert np.isclose(ours, ref, rtol=1e-7, atol=0.0)
