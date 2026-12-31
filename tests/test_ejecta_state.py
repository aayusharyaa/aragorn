"""Unit tests for simulation state structures in ``aragorn.ejecta_state``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from aragorn.atomic.element import Element, LineList
from aragorn.constants import AMU
from aragorn.ejecta_state import (
    DiluteBlackbody,
    EjectaGrid,
    EnergyDeposition,
    PlasmaState,
    SpectralRadiationField,
)


def _make_toy_element() -> Element:
    return Element(
        symbol="He",
        atomic_number=2,
        atomic_mass_amu=4.0026,
        stage_names=("He I", "He II"),
        stage_charges=(0, 1),
        stage_offsets=(0, 2, 3),
        state_names=("He I 1S", "He I 2S", "He II ground"),
        stage_of_state=jnp.array([0, 0, 1], dtype=jnp.int32),
        charge_of_state=jnp.array([0, 0, 1], dtype=jnp.int32),
        energy_ev=jnp.array([0.0, 19.82, 0.0], dtype=jnp.float64),
        ion_energy_ev=jnp.array([24.5874], dtype=jnp.float64),
        statistical_weight=jnp.array([1.0, 3.0, 2.0], dtype=jnp.float64),
        lines=LineList(
            lower_idx=jnp.array([0], dtype=jnp.int64),
            upper_idx=jnp.array([1], dtype=jnp.int64),
            einstein_a_s1=jnp.array([1.0], dtype=jnp.float64),
            oscillator_strength=jnp.array([0.0], dtype=jnp.float64),
            wavelength_angstrom=jnp.array([625.6], dtype=jnp.float64),
        ),
    )


def _make_toy_ejecta(n_cells: int = 3) -> EjectaGrid:
    return EjectaGrid(
        time_s=jnp.float64(1.43 * 86400.0),
        radius_cm=jnp.linspace(1.0e14, 3.0e14, n_cells, dtype=jnp.float64),
        dr_cm=jnp.full((n_cells,), 1.0e14, dtype=jnp.float64),
        volume_cm3=jnp.full((n_cells,), 1.0e42, dtype=jnp.float64),
        density_g_cm3=jnp.array([1.0e-13, 1.0e-14, 1.0e-15], dtype=jnp.float64),
        velocity_cm_s=jnp.array([0.2, 0.3, 0.4], dtype=jnp.float64) * 2.99792458e10,
        element_symbols=("He",),
        mass_fractions=jnp.full((n_cells, 1), 0.5, dtype=jnp.float64),
        clumping_f=jnp.array([1.0, 0.1, 1.0], dtype=jnp.float64),
        is_cds_slab=jnp.array([False, False, True]),
        dv_turb_cm_s=jnp.array([0.0, 0.0, 2.0e7], dtype=jnp.float64),
    )


def test_ejecta_number_density_and_clumping() -> None:
    he = _make_toy_element()
    ejecta = _make_toy_ejecta()

    n_clump = ejecta.element_number_density(he, use_clump_density=True)
    n_mean = ejecta.element_number_density(he, use_clump_density=False)
    expected_mean = ejecta.density_g_cm3 * 0.5 / (he.atomic_mass_amu * AMU)

    assert np.allclose(n_mean, expected_mean)
    assert np.allclose(n_clump[1], 10.0 * n_mean[1])  # clumping_f = 0.1 -> 10x local density


def test_plasma_state_occupancies_and_jit() -> None:
    he = _make_toy_element()
    ejecta = _make_toy_ejecta()
    occ = jnp.array([[0.7, 0.1, 0.2], [0.5, 0.2, 0.3], [0.1, 0.1, 0.8]], dtype=jnp.float64)
    plasma = PlasmaState(
        temperature_e_k=jnp.array([5000.0, 4500.0, 8000.0], dtype=jnp.float64),
        electron_density_cm3=jnp.array([1.0e8, 1.0e7, 1.0e9], dtype=jnp.float64),
        level_occupancies={"He": occ},
        converged=jnp.array([True, True, True]),
        max_residual=jnp.array([1.0e-15, 1.0e-15, 1.0e-15], dtype=jnp.float64),
    )

    @jax.jit
    def get_densities(ej: EjectaGrid, st: PlasmaState, elem: Element) -> jax.Array:
        return st.number_densities(ej, elem)

    n_levels = get_densities(ejecta, plasma, he)
    assert n_levels.shape == (3, 3)
    assert np.allclose(jnp.sum(n_levels, axis=-1), ejecta.element_number_density(he))


def test_radiation_fields_and_deposition() -> None:
    bb = DiluteBlackbody(
        temperature_rad_k=jnp.array([4400.0, 4400.0], dtype=jnp.float64),
        dilution=jnp.array([0.5, 0.2], dtype=jnp.float64),
    )
    spec = SpectralRadiationField(
        frequency_hz=jnp.geomspace(1.0e13, 1.0e16, 10, dtype=jnp.float64),
        j_continuum=jnp.ones((2, 10), dtype=jnp.float64),
        j_lines={"He": jnp.ones((2, 1), dtype=jnp.float64)},
    )
    dep = EnergyDeposition(
        e_dot_gamma_erg_s_cm3=jnp.array([1.0e-3, 2.0e-3], dtype=jnp.float64),
        e_dot_local_erg_s_cm3=jnp.array([5.0e-4, 5.0e-4], dtype=jnp.float64),
        e_dot_xray_erg_s_cm3=jnp.zeros(2, dtype=jnp.float64),
        q_dot_ev_s=jnp.array([1.0, 1.0], dtype=jnp.float64),
    )
    assert bb.dilution.shape == (2,)
    assert spec.j_lines["He"].shape == (2, 1)
    assert dep.q_dot_ev_s is not None
    assert np.allclose(dep.total_erg_s_cm3, [1.5e-3, 2.5e-3])


def test_ejecta_validation_catches_bad_clumping() -> None:
    ejecta = _make_toy_ejecta()
    with pytest.raises(ValueError, match="clumping_f"):
        EjectaGrid(
            time_s=ejecta.time_s,
            radius_cm=ejecta.radius_cm,
            dr_cm=ejecta.dr_cm,
            volume_cm3=ejecta.volume_cm3,
            density_g_cm3=ejecta.density_g_cm3,
            velocity_cm_s=ejecta.velocity_cm_s,
            element_symbols=ejecta.element_symbols,
            mass_fractions=ejecta.mass_fractions,
            clumping_f=jnp.array([0.0, 0.5, 1.0], dtype=jnp.float64),
            is_cds_slab=ejecta.is_cds_slab,
            dv_turb_cm_s=ejecta.dv_turb_cm_s,
        )
