"""Container for ejecta spatial grid, and per-cell elemental composition,
local radiation field in each cell, non-thermal energy deposition (radioactivity, CSM, etc.)

The topology of the spatial mesh and ejecta structures (e.g. equatorial tori, polar outflows, etc.)
are handled in ``geometry.py``. 

A stacked sequence of ``(EjectaGrid, PlasmaState)`` snapshots along the
observer's equal-arrival-time surface will later be used to compute spectra.
"""

from __future__ import annotations

import equinox as eqx
import jax
import numpy as np

from aragorn._utils import is_concrete
from aragorn.atomic.element import Element
from aragorn.constants import AMU


class EjectaGrid(eqx.Module):
    """Flattened per-cell ejecta properties at a single comoving epoch.
    """

    # Scalar (0-D) epoch shared by the whole snapshot
    # store as a jax array to avoid triggering JIT recompilation upon changing the epoch
    time_s: jax.Array  # comoving time since explosion/merger [s]

    # Per-cell 1D vectors of shape (n_cells,)
    radius_cm: jax.Array  # cell-center radii [cm]
    dr_cm: jax.Array  # cell radial thicknesses [cm]
    volume_cm3: jax.Array  # geometric cell volumes [cm^3]
    density_g_cm3: jax.Array  # shell-averaged mass densities [g cm^-3]
    velocity_cm_s: jax.Array  # radial expansion speeds [cm s^-1]
    # note that `velocity_cm_s` is stored explicitly alongside `radius_cm` so both
    # homologously expanding ejecta cells (v=r/t) and non-homologous cool
    # dense shell cells (is_cds_slab = True, where v_cds!=r/t) share
    # the same uniform array layout without branching.

    # Composition: element names + per-cell mass fractions (n_cells, n_elements)
    element_symbols: tuple[str, ...] = eqx.field(static=True)
    mass_fractions: jax.Array  # shape (n_cells, n_elements)

    # Sub-grid clumping & non-homologous CDS slab flags, shape (n_cells,)
    clumping_f: jax.Array  # volume filling factor in (0, 1] (1.0 = smooth)
    is_cds_slab: jax.Array  # bool mask: False = homologous Sobolev, True = CDS slab
    dv_turb_cm_s: jax.Array  # microturbulent Doppler widths [cm s^-1] (0 for Sobolev)

    @property
    def n_cells(self) -> int:
        return int(self.radius_cm.shape[0])

    @property
    def n_elements(self) -> int:
        return len(self.element_symbols)

    @property
    def clump_density_g_cm3(self) -> jax.Array:
        """True local mass density inside clumps: ``density_g_cm3 / clumping_f``."""
        return self.density_g_cm3 / self.clumping_f

    def element_number_density(
        self,
        element: Element,
        *,
        use_clump_density: bool = True,
    ) -> jax.Array:
        """Total number density [cm^-3] of ``element`` in each cell.

        Uses local clump density (``rho / f``) by default because microphysics
        (collisions, recombination, ionization) occurs inside the clumps; pass
        ``use_clump_density=False`` for shell-averaged density. When
        ``clumping_f = 1.0`` both are identical.
        """
        idx = self.element_symbols.index(element.symbol)
        rho = self.clump_density_g_cm3 if use_clump_density else self.density_g_cm3
        return rho * self.mass_fractions[:, idx] / (element.atomic_mass_amu * AMU)

    def __check_init__(self) -> None:
        """Catch mismatched cell counts and unphysical density/clumping values."""
        if self.time_s.ndim != 0:
            raise ValueError(f"time_s must be a 0-D scalar array, got shape {self.time_s.shape}")
        n_cells = int(self.radius_cm.shape[0])
        n_elem = len(self.element_symbols)
        for name, arr in (
            ("dr_cm", self.dr_cm),
            ("volume_cm3", self.volume_cm3),
            ("density_g_cm3", self.density_g_cm3),
            ("velocity_cm_s", self.velocity_cm_s),
            ("clumping_f", self.clumping_f),
            ("is_cds_slab", self.is_cds_slab),
            ("dv_turb_cm_s", self.dv_turb_cm_s),
        ):
            if arr.shape != (n_cells,):
                raise ValueError(f"{name} must have shape ({n_cells},), got {arr.shape}")
        if self.mass_fractions.shape != (n_cells, n_elem):
            raise ValueError(
                f"mass_fractions must have shape ({n_cells}, {n_elem}), "
                f"got {self.mass_fractions.shape}"
            )

        if is_concrete(self.density_g_cm3) and is_concrete(self.clumping_f):
            rho = np.asarray(self.density_g_cm3)
            f_clump = np.asarray(self.clumping_f)
            if np.any(rho < 0.0) or not np.all(np.isfinite(rho)):
                raise ValueError("density_g_cm3 must be finite and non-negative")
            if np.any((f_clump <= 0.0) | (f_clump > 1.0)):
                raise ValueError("clumping_f must lie in (0, 1]")


# Radiation field entering NLTE (analytic dilute BB or computed multi-frequency)

class DiluteBlackbody(eqx.Module):
    """Analytic diluted blackbody field ``J_nu = dilution * B_nu(T_rad)``.

    Both fields are 1D per-cell vectors of shape ``(n_cells,)``.
    """

    temperature_rad_k: jax.Array  # per-cell radiation temperature T_R [K]
    dilution: jax.Array  # per-cell geometric dilution factor W


class SpectralRadiationField(eqx.Module):
    """Computed multi-frequency radiation field from deterministic transport.

    Parameters
    ----------
    frequency_hz: jax.Array
        holds the frequency grid
    j_continuum: jax.Array
        holds the angle-averaged continuum mean intensity J_nu [erg s^-1 cm^-2 Hz^-1 sr^-1]
    j_lines: dict[str, jax.Array]
        maps each element symbol to its per-cell, per-line blue-wing mean intensity
        J^b_l entering each Sobolev resonance zone.
    """

    frequency_hz: jax.Array  # shared continuum grid, shape (n_nu,) [Hz]
    j_continuum: jax.Array  # shape (n_cells, n_nu) [erg s^-1 cm^-2 Hz^-1 sr^-1]
    j_lines: dict[str, jax.Array]  # symbol -> (n_cells, n_lines) [erg s^-1 cm^-2 Hz^-1 sr^-1]


# define a type alias that can enter NLTE solvers the same way
# regardless of whether it's a dilute blackbody or self-consistent J_\nu
type RadiationField = DiluteBlackbody | SpectralRadiationField


class EnergyDeposition(eqx.Module):
    """Per-cell absorbed non-thermal power density (post-thermalization).

    The volumetric rates such as e_dot_gamma_erg_s_cm3 have already factored in
    their thermalization efficiencies (from either the full gamma-ray transport
    or analytic prescriptions in ``heating.py``).

    ``q_dot_ev_s`` is an optional per-particle non-thermal heating rate
    (eV s^-1 per ion) for calculating the non-thermal ionization rate as
    Gamma_nt = q_dot_ev_s / work_per_ion_ev
    """

    e_dot_gamma_erg_s_cm3: jax.Array  # absorbed gamma-ray power [erg s^-1 cm^-3]
    e_dot_local_erg_s_cm3: jax.Array  # absorbed beta/alpha/e+ power [erg s^-1 cm^-3]
    e_dot_xray_erg_s_cm3: jax.Array  # absorbed shock/magnetar X-ray power [erg s^-1 cm^-3]
    q_dot_ev_s: jax.Array | None = None  # per-particle rate [eV s^-1] (Gamma_nt = q_dot/W)

    @property
    def total_erg_s_cm3(self) -> jax.Array:
        """Total volumetric deposited power [erg s^-1 cm^-3]."""
        return self.e_dot_gamma_erg_s_cm3 + self.e_dot_local_erg_s_cm3 + self.e_dot_xray_erg_s_cm3


class PlasmaState(eqx.Module):
    """Per-cell thermodynamic and NLTE state of the plasma at one epoch.
    """

    temperature_e_k: jax.Array  # per-cell comoving electron temperature T_e [K]
    electron_density_cm3: jax.Array  # per-cell free electron density n_e [cm^-3]
    level_occupancies: dict[str, jax.Array]  # symbol -> (n_cells, n_states), sums to 1
    converged: jax.Array  # bool per cell
    max_residual: jax.Array  # max relative linear residual ||M n||/(||M|| ||n||)

    def number_densities(
        self,
        ejecta: EjectaGrid,
        element: Element,
        *,
        use_clump_density: bool = True,
    ) -> jax.Array:
        """Get level populations in number densities n_i [cm^-3] from fractional occupancies.

        Returns an array of shape ``(n_cells, n_states)``.
        """
        n_elem = ejecta.element_number_density(element, use_clump_density=use_clump_density)
        return self.level_occupancies[element.symbol] * n_elem[:, None]