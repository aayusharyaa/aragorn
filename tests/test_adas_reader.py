"""Unit tests for kilonova / ADAS / Dougan / Ballance raw file readers."""

from pathlib import Path

import numpy as np
import pytest
from aragorn.atomic.data.adas_reader import (
    config_parity,
    parse_config_shells,
    read_adas_recomb,
    read_adf04,
    read_photoion_cross_sections,
    read_recombination_csv,
)


def test_parse_config_shells_and_parity() -> None:
    assert parse_config_shells("4s24p64d5p") == [(4, 0, 2), (4, 1, 6), (4, 2, 1), (5, 1, 1)]
    assert config_parity("4s24p65s") == 0  # even
    assert config_parity("4s24p65p") == 1  # odd
    assert config_parity("4s24p64d5p") == 1  # d(2) + p(1) -> odd


def test_read_adf04_both_header_styles(tmp_path: Path) -> None:
    standard = (
        "  SR+1    +1   38   37\n"
        "   1  5s(2S)        (2)0( 0.5)     0.00\n"
        "   2  4d(2D)        (2)2( 1.5) 14555.90\n"
        "   3  5p(2P)        (2)1( 0.5) 23715.19\n"
        "  -1\n"
        "   2.00    3   1.00+03  5.00+03  1.00+04\n"
        "   2   1  2.56+00  1.20+00  1.50+00  1.80+00  2.00+00\n"
        "   3   1  1.28+08  5.00+00  6.00+00  7.00+00  8.00+00\n"
        "   3   2  1.00-30  0.50+00  0.60+00  0.70+00  0.80+00\n"
        "  -1\n"
    )
    annotated = standard.replace(
        "   2.00    3   1.00+03  5.00+03  1.00+04\n",
        "# NOTE: annotated copy\nA-value  1.00+03  5.00+03  1.00+04  1.00+100\n",
    )
    f_std = tmp_path / "std.adf04"
    f_ann = tmp_path / "ann.adf04"
    f_std.write_text(standard)
    f_ann.write_text(annotated)

    d_std = read_adf04(f_std)
    d_ann = read_adf04(f_ann)

    assert len(d_std.levels) == 3
    assert list(d_std.levels["g"]) == [2, 4, 2]
    assert np.allclose(d_std.temperatures_k, [1000.0, 5000.0, 10000.0])
    assert np.allclose(d_std.temperatures_k, d_ann.temperatures_k)
    assert list(d_std.upper_idx) == [1, 2, 2]
    assert list(d_std.lower_idx) == [0, 0, 1]
    assert np.allclose(d_std.einstein_a, [2.56, 1.28e8, 0.0])  # 1.00-30 -> 0.0
    assert np.allclose(d_std.upsilon, d_ann.upsilon)


def test_read_adf04_rejects_inverted_energy(tmp_path: Path) -> None:
    bad = (
        "  BAD\n"
        "   1  5s(2S)  (2)0( 0.5)     0.00\n"
        "   2  5p(2P)  (2)1( 0.5) 20000.00\n"
        "  -1\n"
        "   2.00   3   1.00+03  5.00+03\n"
        "   1   2  1.00+07  1.00+00  2.00+00  3.00+00\n"
        "  -1\n"
    )
    f_bad = tmp_path / "bad.adf04"
    f_bad.write_text(bad)
    with pytest.raises(ValueError, match="E_upper < E_lower"):
        read_adf04(f_bad)


def test_read_photoionization_op_and_recomb_csv(tmp_path: Path) -> None:
    op_text = (
        "  1  38  37  200  1  -0.8107  3\n"
        "  0.8107  1.50\n"
        "  1.0000  1.10\n"
        "  2.0000  0.20\n"
    )
    op_file = tmp_path / "x3837.op"
    op_file.write_text(op_text)
    blocks = read_photoion_cross_sections(op_file)
    assert len(blocks) == 1
    assert blocks[0].spin_mult == 2
    assert blocks[0].orbital_l == 0
    assert np.isclose(blocks[0].j_value, 0.5)
    assert np.allclose(blocks[0].sigma_mb, [1.50, 1.10, 0.20])

    csv_file = tmp_path / "recomb.csv"
    csv_file.write_text("T,alpha\n5000.0,1.0e-12\n1000.0,3.0e-12\n")
    temps, alpha = read_recombination_csv(csv_file, rate_column=1)
    assert np.allclose(temps, [1000.0, 5000.0])
    assert np.allclose(alpha, [3.0e-12, 1.0e-12])


def test_read_adas_recomb_minimal(tmp_path: Path) -> None:
    text = (
        "  NLVL = 2\n"
        "  PARENT LEVEL INDEXING\n"
        "    1  4P6 4D1   ( 2) 2( 1.5)     0.00\n"
        "  RESOLVED LEVEL INDEXING\n"
        "    1   1  4P6 5S2   ( 1) 0( 0.0)     0.00\n"
        "    2   1  4P6 4D1 5S1 ( 3) 2( 1.0)  840.20*\n"
        "  PRTI= 1\n"
        "  INDX TE= 1.00E+03 2.00E+03\n"
        "           5.00E+03 1.00E+04\n"
        "    1  1.00E-12 2.00E-12 3.00E-12 4.00E-12\n"
        "    2  5.00E-13 6.00E-13 7.00E-13 8.00E-13\n"
        "  ILREP\n"
        "    1  9.99E-10 9.99E-10 9.99E-10 9.99E-10\n"
        "  T(K)      PRTI=1\n"
        "  1.00E+03  2.00E-12\n"
        "  5.00E+03  4.00E-12\n"
    )
    recomb_file = tmp_path / "test_adf09.txt"
    recomb_file.write_text(text)

    data = read_adas_recomb(recomb_file)
    assert len(data.parents) == 1
    assert len(data.levels) == 2
    assert bool(data.levels.loc[0, "calibrated"]) is True
    assert bool(data.levels.loc[1, "calibrated"]) is False
    assert np.allclose(data.temperatures_k, [1000.0, 2000.0, 5000.0, 10000.0])
    assert data.resolved[1].shape == (2, 4)
    assert np.isclose(data.resolved[1][0, 0], 1.0e-12)  # ILREP not overwritten
    assert data.totals is not None
    assert np.allclose(data.totals["parent_1"], [2.0e-12, 4.0e-12])
