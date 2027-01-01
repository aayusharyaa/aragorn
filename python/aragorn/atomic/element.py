"""A data structure to hold multiple ions of a given ``Element``
and its associated atomic data (`LineList`, `PhotoionizationTable`, etc.)

Different atomic data formats (CMFGEN light elements, ADAS, or NIST) will end up as
the same `Element`, which is decorated as an Equinox module, making it a dataclass
that is automatically seen as a pytrees object by JAX.

Units are encoded in field names (``_ev``, ``_angstrom``) for readability and safety.
"""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from aragorn._utils import is_concrete
from aragorn.constants import ANGSTROM_TO_CM, C_LIGHT, EV_TO_ERG, H_PLANCK

_RYDBERG_EV = 13.605693122994
_HZ_PER_EV = EV_TO_ERG / H_PLANCK

# Provenance codes for analytic bound-bound electron collision fallbacks
# in case R-Matrix or other collision rates are not available
FALLBACK_VAN_REGEMORTER: int = 1 # van Regemorter (1962) formula for E1-allowed lines (Omega ~ f_lu)
FALLBACK_CMFGEN_OMEGA_F0: int = 2 # CMFGEN constant fallback Omega for forbidden (f_lu = 0) pairs ("OMEGA if f=0")
FALLBACK_MULHOLLAND_AXELROD: int = 3 # Axelrod (1980) or modified Axelrod in Mulholland et al (2024) for r-process elements


class LineList(eqx.Module):
    """Bound-bound radiative transitions (one entry per line, upper -> lower).
    """

    lower_idx: jax.Array
    upper_idx: jax.Array
    einstein_a_s1: jax.Array        # [s^-1]
    oscillator_strength: jax.Array  # absorption f_lu
    wavelength_angstrom: jax.Array  # vacuum wavelength [A]

    @property
    def n_lines(self) -> int:
        return int(self.lower_idx.shape[0])

    @property
    def wavelength_cm(self) -> jax.Array:
        """Vacuum transition wavelengths [cm].
        """
        return self.wavelength_angstrom * ANGSTROM_TO_CM

    @property
    def frequency_hz(self) -> jax.Array:
        """Rest-frame transition frequencies [Hz].
        """
        return C_LIGHT / self.wavelength_cm


class TwoPhotonList(eqx.Module):
    """Spontaneous two-photon transitions (e.g. H I 2s->1s, He I 2^1S->1^1S).
    """

    lower_idx: jax.Array
    upper_idx: jax.Array
    einstein_a_s1: jax.Array        # effective two-photon decay rate [s^-1]


class CollisionList(eqx.Module):
    """Electron-impact bound-bound collisions (tabulated Upsilon(T) + fallbacks).

    Tabulated pairs share one common temperature grid per element so all ions
    interpolate in a single vectorized GPU call. Analytic fallback pairs store
    one provenance code per transition pair (van Regemorter, CMFGEN constant
    ``Omega_f0``, or Axelrod/Mulholland) evaluated at the live electron T_e.
    """

    # Tabulated effective collision strengths: one entry per tabulated pair
    lower_idx: jax.Array
    upper_idx: jax.Array
    temperatures_k: jax.Array  # strictly increasing [K]
    upsilon: jax.Array # shape (n_tabulated_pairs, n_temperatures)

    # Analytic fallback pairs (None if all collisions are tabulated)
    fallback_lower_idx: jax.Array | None = None
    fallback_upper_idx: jax.Array | None = None
    fallback_kind: jax.Array | None = None  # FALLBACK_* provenance code
    fallback_param: jax.Array | None = None  # f_lu * scale, constant Omega, or Axelrod alpha


class PhotoionizationTable(eqx.Module):
    """Bound-free photoionization cross sections sigma(nu) [cm^2].

    Each row is one ionization route (bound level -> parent level in next ion),
    supporting both multi-parent CMFGEN routes (``phot_data_A/B/...``) and
    single-parent kilonova tables (Dougan, x3938, Kramers). When
    ``use_milne_rr=True``, radiative and stimulated recombination are derived
    directly via the Milne relation, guaranteeing exact detailed balance.
    """

    lower_idx: jax.Array            # bound state in ion k
    upper_idx: jax.Array            # target parent state in ion k+1
    threshold_ev: jax.Array         # ionization edge [eV]
    frequency_hz: jax.Array         # shape (n_routes, n_energy) [Hz]
    sigma_cm2: jax.Array            # shape (n_routes, n_energy) [cm^2]
    use_milne_rr: bool = eqx.field(static=True, default=True)


class RecombinationTable(eqx.Module):
    """Tabulated recombination coefficients alpha(T) [cm^3 s^-1] (ADAS RR/DR).

    Used for kilonova elements (Sr, Y, Zr) where external RR/DR tables are
    provided separately from photoionization cross sections.
    """

    source_idx: jax.Array           # recombining ion state
    target_idx: jax.Array           # recombined lower state
    scale: jax.Array                # branching / multiplicity weight
    group_of_channel: jax.Array
    parent_energy_ev: jax.Array
    parent_g: jax.Array
    log10_temperature_k: jax.Array
    table: jax.Array                # shape (n_parents, n_rows, n_temperatures)
    group_of_row: jax.Array
    n_groups: int = eqx.field(static=True)
    log_interpolation: bool = eqx.field(static=True, default=True)
    is_dielectronic: bool = eqx.field(static=True, default=False)


class RecombinationTail(eqx.Module):
    """High-n Rydberg recombination tail: max(ALFT_total - sum(resolved), 0).
    """

    source_idx: jax.Array
    target_idx: jax.Array
    parent_energy_ev: jax.Array
    parent_g: jax.Array
    log10_temperature_total: jax.Array
    log10_alpha_total: jax.Array
    log10_temperature_res: jax.Array
    log10_alpha_resolved: jax.Array


class CollisionalIonizationTable(eqx.Module):
    """Electron-impact collisional ionization (and thermodynamic 3-body inverse).

    Supports three sources:
    (i) tabulated cross sections ``sigma(E)`` (e.g. Ballance DW-CA),
    (ii) tabulated ``Omega_CI(T)`` (CMFGEN ``'I'`` rows),
    (iii) and analytic Seaton (kind=1) or Lotz 1967 (kind=2) fallbacks.
    """

    # Transitions with tabulated sigma(E) (Maxwellian-averaged at T_e)
    sigma_lower_idx: jax.Array | None = None
    sigma_upper_idx: jax.Array | None = None
    sigma_energy_ev: jax.Array | None = None  # shape (n_sigma_channels, n_energy) [eV]
    sigma_cm2: jax.Array | None = None  # shape (n_sigma_channels, n_energy) [cm^2]

    # Tabulated Omega_CI(T) channels (CMFGEN 'I' rows)
    omega_lower_idx: jax.Array | None = None
    omega_upper_idx: jax.Array | None = None
    omega_threshold_ev: jax.Array | None = None
    omega_temperatures_k: jax.Array | None = None
    omega: jax.Array | None = None  # shape (n_omega_channels, n_temperatures)

    # Analytic fallback channels (kind: 1 = Seaton threshold, 2 = Lotz 1967)
    fallback_lower_idx: jax.Array | None = None
    fallback_upper_idx: jax.Array | None = None
    fallback_threshold_ev: jax.Array | None = None
    fallback_param: jax.Array | None = None  # threshold sigma [cm^2] or valence electron count
    fallback_kind: jax.Array | None = None


class NonThermalTable(eqx.Module):
    """Non-thermal electron ionization channels (work-per-ion table mode).
    """

    lower_idx: jax.Array  # ionizing state
    upper_idx: jax.Array  # target ground state of next ion
    work_per_ion_ev: jax.Array


@dataclass(frozen=True)
class IonDataSummary:
    """Per-ion counts of atomic data coverage and fallback approximations.
    """

    stage_name: str
    n_levels: int
    n_lines: int
    n_coll_tabulated: int = 0
    n_coll_van_regemorter: int = 0
    n_coll_mulholland_axelrod: int = 0
    n_coll_constant_omega: int = 0
    n_pi_tabulated: int = 0
    n_pi_hydrogenic: int = 0
    n_pi_missing: int = 0
    lowest_missing_pi_ev: float | None = None
    pi_source: str = ""
    recomb_source: str = ""
    ci_source: str = ""
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class AtomicDataSummary:
    """Startup provenance report for one element (stored once, never per cell).
    """

    symbol: str
    source_dataset: str
    ions: tuple[IonDataSummary, ...] = ()

    def format_table(self) -> str:
        """Render a compact table summarizing data coverage and fallbacks.

        Returns
        -------
        table : `str`
            Multi-line ASCII summary suitable for startup run logs.
        """
        header = (
            f"[{self.symbol}] dataset={self.source_dataset}\n"
            f"  {'Ion':<7} {'Levels':>6} {'Lines':>7} {'Coll(Tab)':>9} "
            f"{'van Regemorter':>14} {'Axelrod/Mulholland':>18} "
            f"{'Constant Omega':>14} {'PI(Tab)':>7} {'PI(Hydrogenic)':>14} {'PI(Missing)':>14}"
        )
        rows = [header]
        for ion in self.ions:
            miss_str = str(ion.n_pi_missing)
            if ion.n_pi_missing > 0 and ion.lowest_missing_pi_ev is not None:
                miss_str = f"{ion.n_pi_missing} (>{ion.lowest_missing_pi_ev:.1f}eV)"
            rows.append(
                f"  {ion.stage_name:<7} {ion.n_levels:>6} {ion.n_lines:>7} "
                f"{ion.n_coll_tabulated:>9} {ion.n_coll_van_regemorter:>14} "
                f"{ion.n_coll_mulholland_axelrod:>18} {ion.n_coll_constant_omega:>14} "
                f"{ion.n_pi_tabulated:>7} {ion.n_pi_hydrogenic:>14} {miss_str:>14}"
            )
            for note in ion.notes:
                rows.append(f"    note: {note}")
        return "\n".join(rows)


class Element(eqx.Module):
    """Unified multi-ion atomic model for one element.

    States are stored in strictly ascending ion-stage order. ``stage_offsets``
    (length ``n_stages + 1``) marks the contiguous slice of each ion stage:
    stage ``k`` occupies ``stage_offsets[k] : stage_offsets[k + 1]``.

    Notes
    -----
    ``ion_energy_ev`` has length ``n_stages - 1`` and holds the ground-to-ground
    ionization potential between each consecutive pair of modeled ion stages.
    Optional process tables default to ``None`` when absent for an element.
    """

    symbol: str = eqx.field(static=True)  # e.g. Sr, Fe, Th
    atomic_number: int = eqx.field(static=True)
    atomic_mass_amu: float = eqx.field(static=True)
    stage_names: tuple[str, ...] = eqx.field(static=True)
    stage_charges: tuple[int, ...] = eqx.field(static=True)
    stage_offsets: tuple[int, ...] = eqx.field(static=True)
    state_names: tuple[str, ...] = eqx.field(static=True)

    # Per-state arrays (length = total states across all modeled ion stages)
    stage_of_state: jax.Array       # stage index 0 .. n_stages - 1
    charge_of_state: jax.Array      # physical ion charge q
    energy_ev: jax.Array            # excitation energy [eV] above own ion's ground
    ion_energy_ev: jax.Array        # ground-to-ground IP [eV], length n_stages - 1
    statistical_weight: jax.Array   # g_i = 2J + 1

    # Microphysics process tables (None = process absent for this element)
    lines: LineList
    collisions: CollisionList | None = None
    photoionization: PhotoionizationTable | None = None
    recombination_tables: tuple[RecombinationTable, ...] = ()
    recombination_tails: tuple[RecombinationTail, ...] = ()
    collisional_ionization: CollisionalIonizationTable | None = None
    two_photon: TwoPhotonList | None = None
    nonthermal: NonThermalTable | None = None

    # Summary metadata of loaded atomic data, see :class:`AtomicDataSummary` for contents
    summary: AtomicDataSummary | None = eqx.field(static=True, default=None)

    @property
    def n_states(self) -> int:
        return len(self.state_names)

    @property
    def n_stages(self) -> int:
        return len(self.stage_names)

    @property
    def stage_ground_energy_ev(self) -> jax.Array:
        """Cumulative ground-state energy [eV] of each stage above stage 0.
        """
        if self.n_stages <= 1:
            return jnp.zeros(self.n_stages)
        return jnp.concatenate([jnp.zeros(1), jnp.cumsum(self.ion_energy_ev)])

    @property
    def energy_abs_ev(self) -> jax.Array:
        """Cumulative energy [eV] of every state above stage 0 ground.
        """
        return self.stage_ground_energy_ev[self.stage_of_state] + self.energy_ev

    def stage_slice(self, stage_idx: int) -> slice:
        """Slice selecting all states belonging to ion stage ``stage_idx`` (e.g. Fe II states only)
        """
        return slice(self.stage_offsets[stage_idx], self.stage_offsets[stage_idx + 1])

    def stage_populations(self, populations: jax.Array) -> jax.Array:
        """Sum level populations into ion-stage totals (e.g., 40% He I, 60% He II).
        """
        parts = [
            jnp.sum(populations[..., self.stage_slice(k)], axis=-1)
            for k in range(self.n_stages)
        ]
        return jnp.stack(parts, axis=-1)

    def __check_init__(self) -> None:
        """Safety check to catch mismatched shapes, out-of-bounds line indices, and non-finite inputs.
        """
        n_states, n_stages = len(self.state_names), len(self.stage_names)
        if self.stage_offsets[0] != 0 or self.stage_offsets[-1] != n_states:
            raise ValueError("stage_offsets must span 0 .. n_states")
        if self.energy_ev.shape != (n_states,) or self.statistical_weight.shape != (n_states,):
            raise ValueError("per-state arrays must match len(state_names)")
        if self.ion_energy_ev.shape != (max(n_stages - 1, 0),):
            raise ValueError("ion_energy_ev must have length n_stages - 1")

        # Concrete host-side checks (skipped on JAX tracers inside jit/vmap)
        if is_concrete(self.energy_ev) and is_concrete(self.statistical_weight):
            if not (
                np.all(np.isfinite(np.asarray(self.energy_ev)))
                and np.all(np.isfinite(np.asarray(self.ion_energy_ev)))
                and np.all(np.asarray(self.statistical_weight) > 0.0)
            ):
                raise ValueError("energies must be finite and statistical weights > 0")

        if self.lines.n_lines > 0 and is_concrete(self.lines.lower_idx):
            lo, up = np.asarray(self.lines.lower_idx), np.asarray(self.lines.upper_idx)
            if np.any((lo < 0) | (up < 0) | (lo >= n_states) | (up >= n_states)):
                raise ValueError("line indices out of bounds for state manifold")
            e_abs = np.asarray(self.energy_abs_ev)
            if np.any(e_abs[up] <= e_abs[lo]):
                raise ValueError("every radiative line must satisfy E_upper > E_lower")


def hydrogenic_photoionization(
    threshold_ev: float, residual_charge: float, *, n_points: int = 200, max_ratio: float = 30.0
) -> tuple[np.ndarray, np.ndarray]:
    """Kramers hydrogenic bound-free cross section (Gaunt factor = 1)."""
    n_eff = residual_charge * np.sqrt(_RYDBERG_EV / threshold_ev)
    energy_ev = threshold_ev * np.geomspace(1.0, max_ratio, n_points)
    sigma_cm2 = 7.906e-18 * n_eff / (residual_charge**2) * (threshold_ev / energy_ev) ** 3
    return energy_ev * _HZ_PER_EV, sigma_cm2


def lotz_collisional_ionization(
    threshold_ev: float, *, n_points: int = 100, n_valence: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Lotz (1968) analytic electron-impact collisional ionization cross section."""
    energy_ev = threshold_ev * np.geomspace(1.0, 100.0, n_points)
    sigma_cm2 = (
        4.5e-14 * float(n_valence) * np.log(energy_ev / threshold_ev) / (energy_ev * threshold_ev)
    )
    return energy_ev, np.maximum(sigma_cm2, 0.0)