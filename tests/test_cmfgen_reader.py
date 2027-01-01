"""Unit tests for raw CMFGEN atomic file readers (osc, col, phot, hyd)."""

from pathlib import Path

import numpy as np
import pytest
from aragorn.atomic.data.cmfgen_reader import (
    HydrogenicTables,
    PhotoionizationBlock,
    read_collision_data,
    read_osc,
    read_phot,
    sigma_of_x,
    strip_j,
)


def test_strip_j() -> None:
    assert strip_j("2s2_2p4_3Pe[2]") == "2s2_2p4_3Pe"
    assert strip_j("2s2_2p4_3Pe") == "2s2_2p4_3Pe"


def test_read_osc_dedup_and_energy_swap(tmp_path: Path) -> None:
    # Include a UTF-8 'Å' byte (0xc3 0x85) in a header to verify \x85 NEL trap safety.
    content = (
        "  3   !Number of energy levels\n"
        "  1.096787D+05   !Ionization energy (cm^-1)\n"
        "  2   !Number of transitions\n"
        "  2s_2Se[1/2]   2.0   0.0000\n"
        "  2p_2Po[1/2]   2.0   10000.0\n"
        "  2p_2Po[3/2]   4.0   10050.0\n"
        "  Transition   f   A   Lam(Å)   i-j\n"
        "  2s_2Se[1/2]-2p_2Po[1/2]  0.30D0  1.50D+07  10000.0  1-2\n"
        "  2s_2Se[1/2]-2p_2Po[1/2]  0.30D0  1.50D+07  10000.0  1-2\n"  # duplicate
        "  2p_2Po[3/2]-2s_2Se[1/2]  0.60D0  1.51D+07   9950.2  3-1\n"  # reversed order
    )
    osc_file = tmp_path / "osc_data"
    osc_file.write_bytes(content.encode("utf-8"))

    osc = read_osc(osc_file)
    assert osc.n_levels == 3
    assert np.isclose(osc.ion_energy_cm_inv, 109678.7)
    assert list(osc.lower_idx) == [0, 0]
    assert list(osc.upper_idx) == [1, 2]
    assert np.allclose(osc.einstein_a, [1.50e7, 1.51e7])


def test_read_col_fortran_and_ionization_row(tmp_path: Path) -> None:
    content = (
        "  2   !Number of transitions\n"
        "  1.5D0   !Scaling factor for OMEGA\n"
        "  0.05D0  !Value for OMEGA if f=0\n"
        "  Transition\\T   0.5   1.0   2.0\n"
        "  2s-2p          1.2D0  1.5D0  1.8D0\n"
        "  2s-I           0.1D0  0.2D0  0.3D0\n"
    )
    col_file = tmp_path / "col_data"
    col_file.write_text(content, encoding="ISO-8859-1")

    col = read_collision_data(col_file)
    assert np.allclose(col.temperatures_k, [5000.0, 10000.0, 20000.0])
    assert col.lower_labels == ["2s", "2s"]
    assert col.upper_labels == ["2p", "I"]
    assert np.isclose(col.omega_scale, 1.5)
    assert np.isclose(col.omega_f0, 0.05)
    assert np.allclose(col.omega[0], [1.2, 1.5, 1.8])


def test_read_phot_and_sigma_of_x(tmp_path: Path) -> None:
    content = (
        "  2s2_1Se   !Final state in ion\n"
        "  0.0       !Excitation energy of final state\n"
        "  1.0       !Statistical weight of ion\n"
        "  False     !Split J levels\n"
        "  2s_2Se    !Configuration name\n"
        "  1         !Type of cross-section\n"
        "  3         !Number of cross-section points\n"
        "  6.30D0  1.0D0  3.0D0\n"
        "  2p_2Po    !Configuration name\n"
        "  20        !Type of cross-section\n"
        "  2         !Number of cross-section points\n"
        "  1.0   10.0\n"
        "  2.0    2.5\n"
    )
    phot_file = tmp_path / "phot_data_A"
    phot_file.write_text(content, encoding="ISO-8859-1")

    phot = read_phot(phot_file)
    assert phot.final_state == ["2s2_1Se"]
    assert len(phot.blocks) == 2

    # Type 1: sigma_thr * (beta + (1 - beta)/x) * x^-s = 6.3 * x^-3
    x_grid = np.array([1.0, 2.0, 4.0])
    sigma_type1 = sigma_of_x(phot.blocks[0], x_grid, threshold_ryd=1.0)
    assert np.allclose(sigma_type1, 6.3 * x_grid**-3)

    # Type 20: linear interp on [1, 2], then Kramers (x / x_max)^-3 extrapolation
    sigma_type20 = sigma_of_x(phot.blocks[1], x_grid, threshold_ryd=1.0)
    assert np.allclose(sigma_type20, [10.0, 2.5, 2.5 * (4.0 / 2.0) ** -3])

    # Type 0 -> zeros; Type 3 -> hydrogenic n-shell scaling
    sigma_type0 = sigma_of_x(
        PhotoionizationBlock("x", 0, np.array([])), x_grid, threshold_ryd=1.0
    )
    assert np.allclose(sigma_type0, 0.0)
    hyd = HydrogenicTables(
        u_grid_nl=np.array([1.0, 10.0]),
        sigma_nl_mb={(1, 0): np.array([6.3, 0.0063])},
        u_grid_n=np.array([1.0, 10.0]),
        gaunt_bf_n={1: np.array([1.0, 1.0])},
    )
    sigma_type3 = sigma_of_x(
        PhotoionizationBlock("1s", 3, np.array([1.0, 1.0])),
        x_grid,
        threshold_ryd=1.0,
        hyd_tables=hyd,
    )
    assert np.allclose(sigma_type3, 7.91 / x_grid**3)

    with pytest.raises(NotImplementedError):
        sigma_of_x(PhotoionizationBlock("bad", 99, np.array([1.0])), x_grid, threshold_ryd=1.0)
