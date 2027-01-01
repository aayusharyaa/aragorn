"""
Raw file readers for CMFGEN atomic data (oscillator, collision, photoionization, including hydrogenic tables).
Photoionization cross-section formulas follow John Hillier's CMFGEN
``SUB_PHOT_GEN`` subroutine / ``carsus/io/cmfgen/util.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aragorn.constants import H_PLANCK

# Rydberg energy in erg (CODATA value used in CMFGEN offset formulas)
RYDBERG_ERG: float = 2.1798723611e-11


def _parse_fortran_float(token: str) -> float:
    """Parse a Fortran-formatted float such as ``'1.0D0'`` or ``'1.0d-3'``."""
    return float(token.replace("D", "E").replace("d", "e"))


def _read_lines(path: str | Path) -> list[str]:
    """Read file lines splitting strictly on ``\\n``.

    Uses ISO-8859-1 because CMFGEN comments occasionally contain UTF-8 'Å',
    whose second byte decodes as ``\\x85`` (NEL); Python's ``splitlines()``
    would break lines inside comments on ``\\x85``.
    """
    with open(path, encoding="ISO-8859-1") as file_handle:
        return file_handle.read().split("\n")


def _parse_header(lines: list[str], max_lines: int | None = None) -> dict[str, str]:
    """Collect ``value  !Key`` header pairs (first occurrence wins)."""
    header: dict[str, str] = {}
    for line in lines[:max_lines]:
        if "!" in line:
            value, key = line.split("!", 1)
            key = key.split("(")[0].strip().rstrip(".")
            value = value.strip()
            if key and value and key not in header:
                header[key] = value
    return header


def strip_j(label: str) -> str:
    """Strip J-level bracket suffix: ``'2s2_2p4_3Pe[2]' -> '2s2_2p4_3Pe'``."""
    return label.split("[", 1)[0]


@dataclass
class OscillatorData:
    """Parsed CMFGEN oscillator-strength file (levels + bound-bound lines)."""

    path: str
    labels: np.ndarray              # (n_levels,) level configuration labels
    statistical_weight: np.ndarray  # (n_levels,) statistical weight g
    energy_cm_inv: np.ndarray       # (n_levels,) energy [cm^-1] above ion ground
    ion_energy_cm_inv: float        # ionization threshold [cm^-1]
    lower_idx: np.ndarray           # (n_lines,) 0-based lower level index
    upper_idx: np.ndarray           # (n_lines,) 0-based upper level index
    oscillator_strength: np.ndarray # (n_lines,) absorption oscillator strength f_lu
    einstein_a: np.ndarray          # (n_lines,) Einstein A_ul [s^-1]
    header: dict[str, str] = field(default_factory=dict)

    @property
    def n_levels(self) -> int:
        return len(self.labels)


_TRANSITION_RE = re.compile(
    r"^\s*(?P<lower_label>\S+?)\s*-\s*(?P<upper_label>\S+)"
    r"\s+(?P<f_val>\S+)\s+(?P<a_val>\S+)\s+(?P<wavelength>\S+)"
    r"\s+(?P<lower_id>\d+)\s*-\s*(?P<upper_id>\d+)"
)


def read_osc(path: str | Path) -> OscillatorData:
    """Parse a CMFGEN ``osc_data`` file into an :class:`OscillatorData` record."""
    
    path_str = str(path)
    lines = _read_lines(path_str)
    header = _parse_header(lines, max_lines=80)
    n_levels = int(header["Number of energy levels"])
    n_transitions = int(header["Number of transitions"])
    ion_energy_cm_inv = _parse_fortran_float(header["Ionization energy"])

    line_idx = next(
        idx for idx, line in enumerate(lines) if "!Number of transitions" in line
    ) + 1
    labels: list[str] = []
    weights: list[float] = []
    energies: list[float] = []
    while len(labels) < n_levels:
        tokens = lines[line_idx].split()
        line_idx += 1
        if len(tokens) < 3:
            continue
        labels.append(tokens[0])
        weights.append(_parse_fortran_float(tokens[1]))
        energies.append(_parse_fortran_float(tokens[2]))

    labels_arr = np.array(labels)
    weights_arr = np.array(weights, dtype=np.float64)
    energies_arr = np.array(energies, dtype=np.float64)

    trans_start = next(
        idx
        for idx in range(line_idx, len(lines))
        if "Transition" in lines[idx] and "Lam" in lines[idx]
    ) + 1
    lower_list: list[int] = []
    upper_list: list[int] = []
    f_list: list[float] = []
    a_list: list[float] = []
    seen_pairs: set[tuple[int, int]] = set()
    for line in lines[trans_start:]:
        match = _TRANSITION_RE.match(line)
        if not match:
            continue
        low_i = int(match["lower_id"]) - 1
        up_j = int(match["upper_id"]) - 1
        if (low_i, up_j) in seen_pairs:  # some CMFGEN files (H I, O II) repeat blocks
            continue
        seen_pairs.add((low_i, up_j))
        lower_list.append(low_i)
        upper_list.append(up_j)
        f_list.append(_parse_fortran_float(match["f_val"]))
        a_list.append(_parse_fortran_float(match["a_val"]))
        if len(lower_list) >= n_transitions:
            break

    lower_idx = np.array(lower_list, dtype=np.int64)
    upper_idx = np.array(upper_list, dtype=np.int64)
    osc_strength = np.array(f_list, dtype=np.float64)
    einstein_a = np.array(a_list, dtype=np.float64)

    # Enforce energy[lower] <= energy[upper]
    needs_swap = energies_arr[lower_idx] > energies_arr[upper_idx]
    lower_idx[needs_swap], upper_idx[needs_swap] = upper_idx[needs_swap], lower_idx[needs_swap]
    return OscillatorData(
        path=path_str,
        labels=labels_arr,
        statistical_weight=weights_arr,
        energy_cm_inv=energies_arr,
        ion_energy_cm_inv=ion_energy_cm_inv,
        lower_idx=lower_idx,
        upper_idx=upper_idx,
        oscillator_strength=osc_strength,
        einstein_a=einstein_a,
        header=header,
    )


@dataclass
class CollisionData:
    """Parsed CMFGEN electron impact collisions data (tabulated ``Omega(T)``)."""

    path: str
    temperatures_k: np.ndarray  # (n_T,) temperatures [K]
    lower_labels: list[str]     # lower level/term labels
    upper_labels: list[str]     # upper level/term labels ('I' = collisional ionization)
    omega: np.ndarray           # (n_rows, n_T) dimensionless effective collision strengths
    omega_scale: float = 1.0    # 'Scaling factor for OMEGA (non-file values)'
    omega_f0: float = 0.1       # 'Value for OMEGA if f=0'
    header: dict[str, str] = field(default_factory=dict)


_COLLISION_RE = re.compile(
    r"^\s*(?P<lower_label>\S+?)\s*-\s*(?P<upper_label>\S+)\s+(?P<values>[-+0-9.EeDd\s]+)$"
)


def read_collision_data(path: str | Path) -> CollisionData:
    """Parse a CMFGEN ``col_data`` file into a :class:`CollisionData` record."""

    path_str = str(path)
    lines = _read_lines(path_str)
    header = _parse_header(lines, max_lines=60)
    n_transitions = int(header.get("Number of transitions", "0"))
    temp_line_idx = next(idx for idx, line in enumerate(lines) if "ransition\\T" in line)
    temperatures_k = (
        np.array(
            [_parse_fortran_float(tok) for tok in lines[temp_line_idx].split()[1:]],
            dtype=np.float64,
        )
        * 1.0e4  # file tabulates T in 10^4 K
    )
    n_temps = len(temperatures_k)

    lower_labels: list[str] = []
    upper_labels: list[str] = []
    omega_rows: list[list[float]] = []
    for line in lines[temp_line_idx + 1 :]:
        if not line.strip():
            if len(lower_labels) >= n_transitions:
                break
            continue
        if "Johnson" in line or "dln_OMEGA" in line:
            break
        match = _COLLISION_RE.match(line)
        if not match:
            continue
        tokens = match["values"].split()
        if len(tokens) < n_temps:
            continue
        lower_labels.append(match["lower_label"])
        upper_labels.append(match["upper_label"])
        omega_rows.append([_parse_fortran_float(val) for val in tokens[:n_temps]])
        if len(lower_labels) >= n_transitions:
            break

    omega = (
        np.array(omega_rows, dtype=np.float64)
        if omega_rows
        else np.zeros((0, n_temps), dtype=np.float64)
    )
    return CollisionData(
        path=path_str,
        temperatures_k=temperatures_k,
        lower_labels=lower_labels,
        upper_labels=upper_labels,
        omega=omega,
        omega_scale=_parse_fortran_float(header.get("Scaling factor for OMEGA", "1.0")),
        omega_f0=_parse_fortran_float(header.get("Value for OMEGA if f=0", "0.1")),
        header=header,
    )


@dataclass
class PhotoionizationBlock:
    """One level/term photoionization cross-section entry in a ``phot_data`` file."""

    name: str                   # configuration (term) name of the initial level(s)
    cross_section_type: int     # CMFGEN cross-section formula code (0..22)
    data: np.ndarray            # (n,) fit coeffs or (n, 2) table [x, sigma_Mb]


@dataclass
class PhotoionizationData:
    """Parsed CMFGEN ``phot_data_*`` file for one parent final-state route."""

    path: str
    final_state: list[str]      # alternative parent labels separated by '/'
    final_exc_hz15: float       # excitation energy of final state [1e15 Hz]
    g_final: float              # statistical weight of parent state
    split_j: bool
    blocks: list[PhotoionizationBlock]
    header: dict[str, str] = field(default_factory=dict)


def read_phot(path: str | Path) -> PhotoionizationData:
    """Parse a CMFGEN ``phot_data_*`` file into a :class:`PhotoionizationData` record."""

    path_str = str(path)
    lines = _read_lines(path_str)
    header = _parse_header(lines, max_lines=60)
    blocks: list[PhotoionizationBlock] = []
    line_idx, n_lines = 0, len(lines)
    while line_idx < n_lines:
        line = lines[line_idx]
        if "!Configuration name" in line:
            name = line.split("!")[0].strip()
            cs_type = int(lines[line_idx + 1].split("!")[0])
            n_points = int(lines[line_idx + 2].split("!")[0])
            line_idx += 3
            rows: list[list[float]] = []
            while len(rows) < n_points and line_idx < n_lines:
                if "!" in lines[line_idx]:  # next block header: block had fewer rows
                    break
                tokens = lines[line_idx].split()
                line_idx += 1
                if not tokens:
                    continue
                rows.append([_parse_fortran_float(tok) for tok in tokens])
            if cs_type in (20, 21, 22):
                data = np.array(rows, dtype=np.float64).reshape(-1, 2)
            elif cs_type == 9:
                data = np.array(rows, dtype=np.float64)
            else:
                data = np.array([val for row in rows for val in row], dtype=np.float64)
            blocks.append(PhotoionizationBlock(name=name, cross_section_type=cs_type, data=data))
            continue
        line_idx += 1

    return PhotoionizationData(
        path=path_str,
        final_state=header.get("Final state in ion", "").split("/"),
        final_exc_hz15=_parse_fortran_float(header.get("Excitation energy of final state", "0")),
        g_final=_parse_fortran_float(header.get("Statistical weight of ion", "1")),
        split_j=header.get("Split J levels", "False").lower().startswith("t"),
        blocks=blocks,
        header=header,
    )


@dataclass
class HydrogenicTables:
    """Hydrogenic ``(n, l)`` photoionization cross sections and ``n``-shell bound-free Gaunt factors."""

    u_grid_nl: np.ndarray                               # (97,) nu / nu_0 grid for (n, l)
    sigma_nl_mb: dict[tuple[int, int], np.ndarray]      # (n, l) -> sigma_H(u) [Mb] (Z=1)
    u_grid_n: np.ndarray                                # (145,) nu / nu_0 grid for n-shell
    gaunt_bf_n: dict[int, np.ndarray]                   # n -> g_bf(u)


def _read_hyd_blocks(path: Path, step_key: str, key_is_nl_pair: bool) -> tuple[np.ndarray, dict]:
    lines = _read_lines(path)
    header = _parse_header(lines, max_lines=40)
    n_points = int(header["Number of values per cross-section"])
    log_step = _parse_fortran_float(header[step_key])
    u_grid = 10.0 ** (log_step * np.arange(n_points))
    line_idx = next(idx for idx, line in enumerate(lines) if f"!{step_key}" in line) + 1
    blocks: dict = {}
    while line_idx < len(lines):
        tokens = lines[line_idx].split()
        if not tokens:
            line_idx += 1
            continue
        quantum_numbers = [int(tok) for tok in tokens]
        line_idx += 1
        values: list[float] = []
        while len(values) < n_points:
            values.extend(_parse_fortran_float(tok) for tok in lines[line_idx].split())
            line_idx += 1
        key = (quantum_numbers[0], quantum_numbers[1]) if key_is_nl_pair else quantum_numbers[0]
        blocks[key] = np.array(values, dtype=np.float64)
    return u_grid, blocks


def read_hyd_tables(hyd_dir: str | Path) -> HydrogenicTables:
    """Load CMFGEN hydrogenic photoionization tables from ``HYD/I/5dec96``."""

    hyd_path = Path(hyd_dir)
    u_grid_nl, log_sigma_nl = _read_hyd_blocks(hyd_path / "hyd_l_data.dat", "L_DEL_U", True)
    sigma_nl_mb = {key: 10.0 ** (vals + 8.0) for key, vals in log_sigma_nl.items()}  # -> Mb
    u_grid_n, gaunt_bf_n = _read_hyd_blocks(hyd_path / "gbf_n_data.dat", "N_DEL_U", False)
    return HydrogenicTables(
        u_grid_nl=u_grid_nl,
        sigma_nl_mb=sigma_nl_mb,
        u_grid_n=u_grid_n,
        gaunt_bf_n=gaunt_bf_n,
    )


def sigma_of_x(
    block: PhotoionizationBlock,
    x: np.ndarray,
    threshold_ryd: float,
    hyd_tables: HydrogenicTables | None = None,
) -> np.ndarray:
    """Evaluate a CMFGEN ``PhotoionizationBlock`` at scaled frequency 
        ``x = nu / nu_t >= 1`` [Mb].
    """
    cs_type, coeffs = block.cross_section_type, block.data
    x_arr = np.asarray(x, dtype=np.float64)

    if cs_type == 0:
        return np.zeros_like(x_arr)

    # Seaton fit (type 7 adds an edge offset nu0 in 1e15 Hz)
    if cs_type in (1, 7):
        if coeffs.size == 1 and coeffs[0] == 0.0:
            return np.zeros_like(x_arr)
        sigma_thr, beta_param, power_s = coeffs[:3]
        if cs_type == 7 and coeffs.size > 3:
            nu0_ryd = coeffs[3] * 1.0e15 * H_PLANCK / RYDBERG_ERG
            inv_u = (1.0 + nu0_ryd / threshold_ryd) / x_arr
            return np.where(
                inv_u < 1.0,
                sigma_thr * (beta_param + (1.0 - beta_param) * inv_u) * inv_u**power_s,
                0.0,
            )
        return sigma_thr * (beta_param + (1.0 - beta_param) / x_arr) * x_arr ** (-power_s)

    # Tabulated [x, sigma_Mb] with Kramers nu^-3 tail
    if cs_type in (20, 21, 22):
        x_table, sigma_table_mb = coeffs[:, 0], coeffs[:, 1]
        sigma_mb = np.interp(x_arr, x_table, sigma_table_mb, left=sigma_table_mb[0], right=0.0)
        above_table = x_arr > x_table[-1]
        sigma_mb[above_table] = sigma_table_mb[-1] * (x_arr[above_table] / x_table[-1]) ** -3.0
        return np.maximum(sigma_mb, 0.0)

    # Hydrogenic pure-n shell: [scale, n]
    if cs_type == 3:
        if hyd_tables is None:
            raise ValueError("hydrogenic tables needed for CMFGEN phot type 3")
        scale, principal_n = coeffs[0], int(round(coeffs[1]))
        gaunt = np.interp(
            np.log(x_arr), np.log(hyd_tables.u_grid_n), hyd_tables.gaunt_bf_n[principal_n]
        )
        return scale * 7.91 / (threshold_ryd * principal_n) * gaunt / x_arr**3

    # Hydrogenic l-split average: [n, l_min, l_max (, nu0)]
    if cs_type in (2, 8):
        if hyd_tables is None:
            raise ValueError("hydrogenic tables needed for CMFGEN phot type 2/8")
        principal_n, l_min, l_max = (int(round(val)) for val in coeffs[:3])
        x_eval = x_arr
        if cs_type == 8 and coeffs.size > 3:
            nu0_ryd = coeffs[3] * 1.0e15 * H_PLANCK / RYDBERG_ERG
            x_eval = x_arr / (1.0 + nu0_ryd / threshold_ryd)
        weighted_sum = np.zeros_like(x_eval)
        for orbital_l in range(l_min, l_max + 1):
            sigma_l = hyd_tables.sigma_nl_mb[(principal_n, orbital_l)]
            weighted_sum += (2 * orbital_l + 1) * np.exp(
                np.interp(
                    np.log(np.maximum(x_eval, 1.0)),
                    np.log(hyd_tables.u_grid_nl),
                    np.log(sigma_l),
                    right=-np.inf,
                )
            )
        weight_total = (l_max - l_min + 1) * (l_max + l_min + 1)
        return np.where(
            x_eval >= 1.0,
            weighted_sum / weight_total / (threshold_ryd * principal_n**2),
            0.0,
        )
    
    # Hummer He I analytic fit
    if cs_type == 6: 
        c0, c1, c2, c3, log_x_break, tail_a, tail_b = coeffs[:7]
        log_x = np.log10(x_arr)
        return np.where(
            log_x < log_x_break,
            10.0 ** (((c3 * log_x + c2) * log_x + c1) * log_x + c0),
            10.0 ** (tail_a + tail_b * log_x),
        )

    # Verner & Yakovlev (1995) partial-shell fits: (n, l, E_thr, E0, sigma0, y_a, p_exp, y_w)
    if cs_type == 9:
        rows = np.atleast_2d(coeffs)
        e_threshold_0 = rows[0, 2]
        total_sigma_mb = np.zeros_like(x_arr)
        for _n, orbital_l, e_thr, e0, sigma0, y_a, p_exp, y_w in rows:
            y_var = x_arr * e_threshold_0 / e0
            q_exp = 5.5 + orbital_l - 0.5 * p_exp
            contrib = (
                sigma0
                * ((y_var - 1.0) ** 2 + y_w**2)
                * y_var ** (-q_exp)
                * (1.0 + np.sqrt(y_var / y_a)) ** (-p_exp)
            )
            total_sigma_mb += np.where(x_arr * e_threshold_0 >= e_thr, contrib, 0.0)
        return total_sigma_mb

    # Opacity Project polynomial fit
    if cs_type == 5:  
        c0, c1, c2, c3, x_break = coeffs[:5]
        log_x = np.log10(np.minimum(x_arr, x_break))
        sigma_mb = 10.0 ** (c0 + log_x * (c1 + log_x * (c2 + log_x * c3)))
        return np.where(x_arr > x_break, sigma_mb * (x_break / x_arr) ** 2, sigma_mb)

    raise NotImplementedError(f"unsupported CMFGEN photoionization cross-section type {cs_type}")
