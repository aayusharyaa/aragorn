"""Unit tests for unified ``Element`` data structures and validation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from aragorn.atomic.element import (
    AtomicDataSummary,
    Element,
    IonDataSummary,
    LineList,
)
from aragorn.constants import ANGSTROM_TO_CM, C_LIGHT


def _make_toy_helium() -> Element:
    """Minimal 2-stage He I (3 levels) + He II (1 lumped ground) Element."""
    energies_ev = jnp.array([0.0, 19.8196, 20.9641, 0.0], dtype=jnp.float64)
    lower = jnp.array([1, 0], dtype=jnp.int64)
    upper = jnp.array([2, 2], dtype=jnp.int64)
    wavelength_a = jnp.array([10833.0, 591.4], dtype=jnp.float64)
    lines = LineList(
        lower_idx=lower,
        upper_idx=upper,
        einstein_a_s1=jnp.array([1.02e7, 1.77e2], dtype=jnp.float64),
        oscillator_strength=jnp.array([0.539, 1.0e-7], dtype=jnp.float64),
        wavelength_angstrom=wavelength_a,
    )
    summary = AtomicDataSummary(
        symbol="He",
        source_dataset="toy_test",
        ions=(
            IonDataSummary(
                stage_name="He I",
                n_levels=3,
                n_lines=2,
                n_coll_tabulated=3,
                n_pi_tabulated=3,
            ),
            IonDataSummary(stage_name="He II", n_levels=1, n_lines=0),
        ),
    )
    return Element(
        symbol="He",
        atomic_number=2,
        atomic_mass_amu=4.0026,
        stage_names=("He I", "He II"),
        stage_charges=(0, 1),
        stage_offsets=(0, 3, 4),
        state_names=("He I 1s2 1S", "He I 2s 3S", "He I 2p 3P", "He II ground"),
        stage_of_state=jnp.array([0, 0, 0, 1], dtype=jnp.int32),
        charge_of_state=jnp.array([0, 0, 0, 1], dtype=jnp.int32),
        energy_ev=energies_ev,
        ion_energy_ev=jnp.array([24.5874], dtype=jnp.float64),
        statistical_weight=jnp.array([1.0, 3.0, 9.0, 2.0], dtype=jnp.float64),
        lines=lines,
        summary=summary,
    )


def test_element_properties_and_stage_populations() -> None:
    he = _make_toy_helium()
    assert he.n_states == 4
    assert he.n_stages == 2
    assert np.allclose(he.energy_abs_ev, [0.0, 19.8196, 20.9641, 24.5874])
    assert np.allclose(he.lines.wavelength_cm, he.lines.wavelength_angstrom * ANGSTROM_TO_CM)
    assert np.allclose(he.lines.frequency_hz, C_LIGHT / he.lines.wavelength_cm)

    pops = jnp.array([[0.6, 0.1, 0.05, 0.25], [0.1, 0.0, 0.0, 0.9]], dtype=jnp.float64)
    stage_pops = he.stage_populations(pops)
    assert stage_pops.shape == (2, 2)
    assert np.allclose(stage_pops, [[0.75, 0.25], [0.1, 0.9]])

    table = he.summary.format_table()
    assert "[He] dataset=toy_test" in table
    assert "He I" in table


def test_element_jit_and_vmap_safe() -> None:
    he = _make_toy_helium()

    @jax.jit
    def total_energy(element: Element, pops: jax.Array) -> jax.Array:
        return jnp.sum(pops * element.energy_abs_ev)

    pops_batch = jnp.array([[0.5, 0.2, 0.1, 0.2], [0.0, 0.0, 0.0, 1.0]], dtype=jnp.float64)
    val = jax.vmap(total_energy, in_axes=(None, 0))(he, pops_batch)
    assert np.isclose(val[1], 24.5874)


def test_element_validation_catches_bugs() -> None:
    he = _make_toy_helium()

    bad_lines = LineList(
        lower_idx=jnp.array([2], dtype=jnp.int64),
        upper_idx=jnp.array([1], dtype=jnp.int64),
        einstein_a_s1=jnp.array([1.0], dtype=jnp.float64),
        oscillator_strength=jnp.array([0.1], dtype=jnp.float64),
        wavelength_angstrom=jnp.array([10833.0], dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="E_upper > E_lower"):
        Element(
            symbol=he.symbol,
            atomic_number=he.atomic_number,
            atomic_mass_amu=he.atomic_mass_amu,
            stage_names=he.stage_names,
            stage_charges=he.stage_charges,
            stage_offsets=he.stage_offsets,
            state_names=he.state_names,
            stage_of_state=he.stage_of_state,
            charge_of_state=he.charge_of_state,
            energy_ev=he.energy_ev,
            ion_energy_ev=he.ion_energy_ev,
            statistical_weight=he.statistical_weight,
            lines=bad_lines,
        )

    with pytest.raises(ValueError, match="finite"):
        Element(
            symbol=he.symbol,
            atomic_number=he.atomic_number,
            atomic_mass_amu=he.atomic_mass_amu,
            stage_names=he.stage_names,
            stage_charges=he.stage_charges,
            stage_offsets=he.stage_offsets,
            state_names=he.state_names,
            stage_of_state=he.stage_of_state,
            charge_of_state=he.charge_of_state,
            energy_ev=he.energy_ev,
            ion_energy_ev=jnp.array([jnp.nan], dtype=jnp.float64),
            statistical_weight=he.statistical_weight,
            lines=he.lines,
        )
