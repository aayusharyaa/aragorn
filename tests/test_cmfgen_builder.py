"""Unit and optional live-dataset tests for ``aragorn.atomic.data.cmfgen_builder``."""

from pathlib import Path

import numpy as np
import pytest
from aragorn.atomic.data.cmfgen_builder import load_cmfgen_element, resolve_cmfgen_root
from aragorn.atomic.element import FALLBACK_CMFGEN_OMEGA_F0, FALLBACK_VAN_REGEMORTER

_LOCAL_CMFGEN_ROOT = Path.home() / "Projects" / "carsus-data-cmfgen" / "atomic"


def _write_synthetic_cmfgen_tree(root: Path) -> None:
    """Create a tiny self-contained CMFGEN tree with Fe I and Fe II."""
    (root / "HYD").mkdir(parents=True)
    fe1 = root / "FE" / "I" / "19apr23"
    fe1.mkdir(parents=True)

    (fe1 / "osc_data").write_text(
        "01-Jan-2023  !Format date\n"
        "4            !Number of energy levels\n"
        "63737.0      !Ionization energy\n"
        "3            !Number of transitions\n"
        "a5D4e  9.0  0.000   1.91  1  1\n"
        "a5D3e  7.0  415.93  1.90  2  2\n"
        "a5D2e  5.0  704.00  1.89  3  3\n"
        "z5Do4o 9.0  25900.0 1.13  4  4\n"
        "Transition  f  A  Lam  i-j\n"
        "a5D4e-a5D3e   0.000E+00  2.50E-03  240425.0  1-2  1\n"
        "a5D4e-z5Do4o  4.100E-02  1.80E+07    3861.0  1-4  2\n"
        "a5D3e-z5Do4o  1.200E-02  6.50E+06    3924.0  2-4  3\n",
        encoding="utf-8",
    )
    (fe1 / "col_data").write_text(
        "2      !Number of transitions\n"
        "2      !Number of T values\n"
        "1.0    !Scaling factor for Omega\n"
        "0.25   !Value for Omega if f=0\n"
        "Transition\\T  0.500  1.000\n"
        "a5D4e-a5D3e   1.200  1.400\n"
        "a5D4e-I       0.500  0.800\n",
        encoding="utf-8",
    )
    (fe1 / "phot_data_A").write_text(
        "01-Jan-2023  !Date\n"
        "1            !Number of energy levels\n"
        "10.0         !Statistical weight of ion\n"
        "a6D9/2e      !Final state in ion\n"
        "a5D4e        !Configuration name\n"
        "20           !Type of cross-section\n"
        "2            !Number of cross-section points\n"
        "1.000  5.000\n"
        "4.000  0.500\n",
        encoding="utf-8",
    )


def test_load_synthetic_cmfgen_element(tmp_path: Path) -> None:
    _write_synthetic_cmfgen_tree(tmp_path)
    fe = load_cmfgen_element("Fe", stages=(0,), data_dir=tmp_path, n_pi_points=30)

    assert fe.symbol == "Fe"
    assert fe.stage_names == ("Fe I", "Fe II")
    assert fe.stage_offsets == (0, 4, 5)
    assert fe.n_states == 5
    assert fe.lines.n_lines == 3
    assert fe.collisions is not None
    assert fe.collisions.lower_idx.shape == (1,)
    assert fe.collisions.fallback_lower_idx.shape == (2,)
    assert np.all(np.asarray(fe.collisions.fallback_kind) == FALLBACK_VAN_REGEMORTER)
    assert fe.photoionization is not None
    assert fe.photoionization.lower_idx.shape == (1,)
    assert fe.photoionization.frequency_hz.shape == (1, 30)
    assert fe.collisional_ionization is not None
    assert fe.collisional_ionization.omega_lower_idx.shape == (1,)
    assert fe.summary is not None
    assert "Fe I" in fe.summary.format_table()


def test_fill_all_collision_pairs_adds_constant_omega(tmp_path: Path) -> None:
    _write_synthetic_cmfgen_tree(tmp_path)
    fe = load_cmfgen_element("Fe", stages=(0,), data_dir=tmp_path, fill_all_collision_pairs=True)
    assert fe.collisions is not None
    assert fe.collisions.fallback_kind.shape == (5,)
    kinds = set(np.asarray(fe.collisions.fallback_kind).tolist())
    assert FALLBACK_VAN_REGEMORTER in kinds
    assert FALLBACK_CMFGEN_OMEGA_F0 in kinds


@pytest.mark.skipif(
    not (_LOCAL_CMFGEN_ROOT / "HYD").is_dir(),
    reason="Requires local carsus-data-cmfgen dataset",
)
def test_live_cmfgen_he_and_fe() -> None:
    root = resolve_cmfgen_root(_LOCAL_CMFGEN_ROOT)
    he = load_cmfgen_element("He", stages=(0, 1), data_dir=root, n_pi_points=40)
    assert he.stage_names == ("He I", "He II", "He III")
    assert he.two_photon is not None
    assert he.two_photon.lower_idx.shape[0] >= 1
    assert he.photoionization is not None
    assert he.summary is not None

    fe = load_cmfgen_element(
        "Fe", stages=(0, 1, 2), data_dir=root, max_levels_per_stage=30, n_pi_points=40
    )
    assert fe.stage_names == ("Fe I", "Fe II", "Fe III", "Fe IV")
    assert fe.stage_offsets == (0, 30, 60, 90, 91)
    assert fe.lines.n_lines > 0
    assert fe.photoionization is not None
