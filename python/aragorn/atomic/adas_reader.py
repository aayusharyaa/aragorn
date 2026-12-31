"""Raw file readers for the atomic data, to parse the following formats

- ADAS ``adf04`` (energy levels, Einstein A-values, effective collision
  strengths ``Upsilon(T)``) e.g. in Mulholland+24
- ADAS ``adf09`` (dielectronic recombination) and ``adf48`` (radiative
  recombination) level-resolved rates with parent levels, and ALFT totals.
- Belfast R-matrix photoionization blocks (e.g. ``x3837.op_*`` by David Dougan for Sr II
 and ``x3938.dat`` by L. Fernandez-Menchero for Y II)
- Connor Ballance gave me DW-CA collisional ionization ``caxout.<shell>`` tables.
- NIST level TSV and line CSV exports
- some simple two-column recombination rate .csv's I got from Connor.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

_L_LETTERS_STD = "spdfghiklmnoq"
_L_LETTERS_ADAS = "spdfghijklmno"


def _parse_adas_float(token: str) -> float:
    """Parse an ADAS / Fortran float such as ``'2.62+00'``, ``'1.00-30'``, or ``'1.0D-3'``.
    """
    cleaned = token.strip().replace("D", "E").replace("d", "e")
    match = re.fullmatch(r"([+-]?\d*\.?\d*)([+-]\d+)", cleaned)
    if match:
        return float(f"{match.group(1)}e{match.group(2)}")
    return float(cleaned)


def parse_config_shells(
    config_str: str | None,
    letters: str = _L_LETTERS_STD,
) -> list[tuple[int, int, int]] | None:
    """Tokenize an electron configuration string into ``[(n, l, occupancy), ...]``.

    Parameters
    ----------
    config_str : `str` or `None`
        Configuration string such as ``'4s24p64d5p'`` or ``'4D1 5P1'``.
    letters : `str`, optional
        Orbital angular-momentum letter alphabet (default standard NIST order;
        use ``_L_LETTERS_ADAS`` for ADAS ``adf09``/``adf48`` strings where
        ``'j'`` denotes ``l = 7``).

    Returns
    -------
    shells : `list` of `tuple` or `None`
        List of ``(principal_n, orbital_l, occupancy)`` tuples, or ``None`` if
        the string cannot be parsed.
    """
    if config_str is None:
        return None
    cleaned = str(config_str).strip().lower().replace(" ", "").replace(".", "")
    tokens = re.findall(r"\d+|[a-z]", cleaned)
    if not tokens or not tokens[0].isdigit():
        return None

    pairs: list[list[str]] = []
    trailing_occ = ""
    idx = 0
    while idx < len(tokens):
        if tokens[idx].isdigit() and idx + 1 < len(tokens) and not tokens[idx + 1].isdigit():
            pairs.append([tokens[idx], tokens[idx + 1]])
            idx += 2
        elif tokens[idx].isdigit() and idx == len(tokens) - 1:
            trailing_occ = tokens[idx]
            idx += 1
        else:
            return None

    shells: list[list[int]] = []
    for k, (digit_run, letter) in enumerate(pairs):
        if letter not in letters:
            return None
        orbital_l = letters.index(letter)
        if k == 0:
            n_str, prev_occ_str = digit_run, ""
        else:
            prev_l = shells[-1][1]
            choice = None
            for n_len in (1, 2):
                if len(digit_run) < n_len:
                    continue
                cand_n, cand_occ = digit_run[-n_len:], digit_run[:-n_len]
                if int(cand_n) <= orbital_l:
                    continue
                if cand_occ and not (1 <= int(cand_occ) <= 4 * prev_l + 2):
                    continue
                choice = (cand_n, cand_occ)
                break
            n_str, prev_occ_str = choice if choice else (digit_run[-1:], digit_run[:-1])
        if k > 0:
            shells[-1][2] = int(prev_occ_str) if prev_occ_str else 1
        shells.append([int(n_str), orbital_l, 1])

    if not shells:
        return None
    shells[-1][2] = int(trailing_occ) if trailing_occ else shells[-1][2]
    return [(n_val, l_val, occ) for n_val, l_val, occ in shells]


def config_parity(config_str: str | None, letters: str = _L_LETTERS_STD) -> int | None:
    """Return configuration parity (``0`` = even, ``1`` = odd, or ``None``).
    """
    shells = parse_config_shells(config_str, letters)
    if not shells:
        return None
    return sum(orbital_l * occ for _n, orbital_l, occ in shells) % 2


# ---------------------------------------------------------------------------
# ADAS adf04 reader (levels, Einstein A-values, Upsilon(T))
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Adf04Data:
    """Parsed ADAS ``adf04`` file (levels, A-values, and collision strengths).

    In ADAS ``adf04`` files, transition rows list ``upper_idx`` FIRST and
    ``lower_idx`` SECOND (1-based in the raw file, converted to 0-based here).
    Placeholder A-values ``<= 1e-29`` (ADAS ``1.00-30``) are preserved in
    ``einstein_a_raw`` and zeroed in ``einstein_a``.
    """

    path: str
    header: str
    levels: pd.DataFrame            # 0-based rows: config, spin_mult, L, J, g, energy_cm_inv
    temperatures_k: np.ndarray      # (n_T,) temperatures [K]
    upper_idx: np.ndarray           # (n_transitions,) 0-based upper level index
    lower_idx: np.ndarray           # (n_transitions,) 0-based lower level index
    einstein_a: np.ndarray          # (n_transitions,) A_{upper->lower} [s^-1] (placeholders -> 0)
    upsilon: np.ndarray             # (n_transitions, n_T) effective collision strengths
    upsilon_infinity: np.ndarray    # (n_transitions,) high-energy limit column (NaN if absent)


_TERM_RE = re.compile(r"\(\s*(\d+)\s*\)\s*(\d+)\s*\(\s*([\d.]+)\s*\)$")
_ADAS_TOKEN_RE = re.compile(r"[+-]?\d+\.\d+[+-]\d+|[+-]?\d+(?:\.\d*)?(?:[EeDd][+-]?\d+)?")


def read_adf04(path: str | Path, text: str | None = None) -> Adf04Data:
    """Parse an ADAS ``adf04`` file into an :class:`Adf04Data` record.

    Handles both original ADAS temperature headers (``2.00  3  T_1 ... T_n``)
    and annotated copies (``A-value  T_1 ... T_n  1.00+100``), as well as
    optional ``#`` comment lines.

    Parameters
    ----------
    path : `str` or `pathlib.Path`
        File path (also used as label if ``text`` is provided directly).
    text : `str`, optional
        Pre-loaded file text (e.g. from a zip archive).

    Returns
    -------
    data : `Adf04Data`
        Parsed levels, temperatures, transitions, A-values, and ``Upsilon(T)``.

    Raises
    ------
    ValueError
        If a level or transition block is malformed, or if a transition's
        first index has lower energy than its second index.
    """
    path_str = str(path)
    if text is None:
        with open(path_str, encoding="ISO-8859-1") as file_handle:
            text = file_handle.read()

    raw_lines = [line.rstrip("\r") for line in text.split("\n")]
    lines = [line for line in raw_lines if line.strip() and not line.lstrip().startswith("#")]
    header = lines[0].strip()

    # 1. Energy levels section (terminated by '-1')
    level_rows: list[dict] = []
    cursor = 1
    while cursor < len(lines) and lines[cursor].strip() != "-1":
        parts = lines[cursor].split()
        level_id = int(parts[0])
        energy_cm_inv = _parse_adas_float(parts[-1])
        config_term_raw = " ".join(parts[1:-1])
        match = _TERM_RE.search(config_term_raw)
        if match:
            spin_mult = int(match.group(1))
            orbital_l = int(match.group(2))
            j_val = float(match.group(3))
            config = config_term_raw[: match.start()].strip()
            # Clean trailing '(2S+1 L)' parenthetical labels if present (e.g. '5s(2S)')
            config_clean = config.split("(")[0].strip() if "(" in config else config
            g_stat = int(round(2.0 * j_val + 1.0))
            level_rows.append(
                {
                    "file_index": level_id,
                    "config": config_clean,
                    "spin_mult": spin_mult,
                    "L": orbital_l,
                    "J": j_val,
                    "g": g_stat,
                    "parity": config_parity(config_clean),
                    "energy_cm_inv": energy_cm_inv,
                }
            )
        else:
            level_rows.append(
                {
                    "file_index": level_id,
                    "config": config_term_raw,
                    "spin_mult": None,
                    "L": None,
                    "J": None,
                    "g": 1,
                    "parity": None,
                    "energy_cm_inv": energy_cm_inv,
                }
            )
        cursor += 1
    levels = pd.DataFrame(level_rows)
    id_to_zero_idx = {int(fid): idx for idx, fid in enumerate(levels["file_index"])}
    cursor += 1  # skip '-1'

    # 2. Temperature header line
    temp_tokens = lines[cursor].split()
    if temp_tokens[0].lower().startswith("a-val"):
        raw_temps = [_parse_adas_float(tok) for tok in temp_tokens[1:]]
    else:
        raw_temps = [_parse_adas_float(tok) for tok in temp_tokens[2:]]
    temperatures_k = np.array([t for t in raw_temps if t < 1.0e50], dtype=np.float64)
    n_temps = len(temperatures_k)
    cursor += 1

    # 3. Transitions & collision strengths (terminated by '-1')
    upper_list: list[int] = []
    lower_list: list[int] = []
    a_list: list[float] = []
    upsilon_rows: list[np.ndarray] = []
    limit_list: list[float] = []

    while cursor < len(lines) and not lines[cursor].strip().startswith("-1"):
        line = lines[cursor]
        cursor += 1
        tokens = _ADAS_TOKEN_RE.findall(line)
        if len(tokens) < 3:
            continue
        up_id, lo_id = int(tokens[0]), int(tokens[1])
        a_val = _parse_adas_float(tokens[2])
        upsilon_vals = [_parse_adas_float(tok) for tok in tokens[3:]]
        if len(upsilon_vals) >= n_temps + 1:
            row_ups = np.array(upsilon_vals[:n_temps], dtype=np.float64)
            lim_val = upsilon_vals[n_temps]
        elif len(upsilon_vals) > 0:
            # Pad short rows by repeating last value (matches legacy loader)
            n_pad = max(0, n_temps - len(upsilon_vals))
            padded = upsilon_vals[:n_temps] + [upsilon_vals[-1]] * n_pad
            row_ups = np.array(padded, dtype=np.float64)
            lim_val = np.nan
        else:
            continue

        upper_list.append(id_to_zero_idx[up_id])
        lower_list.append(id_to_zero_idx[lo_id])
        a_list.append(0.0 if a_val <= 1.0e-29 else a_val)
        upsilon_rows.append(row_ups)
        limit_list.append(lim_val)

    upper_idx = np.array(upper_list, dtype=np.int64)
    lower_idx = np.array(lower_list, dtype=np.int64)
    energies = levels["energy_cm_inv"].to_numpy(dtype=np.float64)
    if upper_idx.size > 0 and np.any(energies[upper_idx] < energies[lower_idx]):
        raise ValueError(f"adf04 file {path_str!r} has transition with E_upper < E_lower")

    upsilon = (
        np.vstack(upsilon_rows)
        if upsilon_rows
        else np.zeros((0, n_temps), dtype=np.float64)
    )
    return Adf04Data(
        path=path_str,
        header=header,
        levels=levels,
        temperatures_k=temperatures_k,
        upper_idx=upper_idx,
        lower_idx=lower_idx,
        einstein_a=np.array(a_list, dtype=np.float64),
        upsilon=upsilon,
        upsilon_infinity=np.array(limit_list, dtype=np.float64),
    )


@dataclass(frozen=True)
class ADASRecombinationData:
    """Parsed ADAS state-selective ``adf09`` (DR) or ``adf48`` (RR) file.

    Notes
    -----
    ``ILREP`` and ``INREP`` representative-level blocks are skipped because they
    re-bin the same total flux already given in ``totals`` (the ``ALFT`` block).
    """

    path: str
    parents: pd.DataFrame               # parent levels in recombining ion
    n_initial_parents: int              # NPRNTI: recombining parents with rate blocks
    levels: pd.DataFrame                # resolved final levels in recombined ion
    temperatures_k: np.ndarray          # (n_T,) temperature grid [K]
    resolved: dict[int, np.ndarray]     # 1-based parent_id -> (n_levels, n_T) [cm^3 s^-1]
    totals: pd.DataFrame | None         # ALFT totals: columns ['T', 'parent_1', ...]


_RECOMB_LEVEL_RE = re.compile(
    r"^\s*(\d+)\s+(\d+|9999)?\s*([A-Za-z0-9 ]+?)\s+"
    r"\(\s*(\d+)\)\s*(\d+|\*)\(\s*(\d+\.\d)\)\s+([\d.]+)(\*?)"
)
_RECOMB_PARENT_RE = re.compile(
    r"^\s*(\d+)\s+([A-Za-z0-9 ]+?)\s+\(\s*(\d+)\)\s*(\d+|\*)\(\s*(\d+\.\d)\)\s+([\d.]+)(\*?)"
)
_SCI_FLOAT_RE = re.compile(r"[-+]?\d\.\d+E[+-]\d+")


def read_adas_recomb(path: str | Path) -> ADASRecombinationData:
    """Parse an ADAS ``adf09`` (DR) or ``adf48`` (RR) recombination file.

    Parameters
    ----------
    path : `str` or `pathlib.Path`
        Path to the ADAS recombination text file.

    Returns
    -------
    data : `AdasRecombData`
        Parent levels, resolved levels, temperatures, per-parent resolved
        recombination arrays, and optional ``ALFT`` totals table.
    """
    path_str = str(path)
    with open(path_str, encoding="ISO-8859-1") as file_handle:
        lines = file_handle.read().split("\n")

    parent_rows: list[dict] = []
    n_initial_parents = 0
    level_rows: list[dict] = []
    temperatures_k: np.ndarray | None = None
    rate_records: dict[int, list[tuple[int, list[float]]]] = {}
    totals: pd.DataFrame | None = None

    section: str | None = None
    active_store: list[tuple[int, list[float]]] | None = None
    current_entry: list | None = None

    def flush_entry() -> None:
        nonlocal current_entry
        if current_entry is not None and active_store is not None:
            active_store.append((current_entry[0], current_entry[1]))
        current_entry = None

    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        raw_line = lines[idx].rstrip("\r")
        stripped = raw_line.strip()
        idx += 1
        if not stripped:
            continue
        if "PARENT LEVEL INDEXING" in stripped:
            section = "parents"
            nprnti_match = re.search(r"NPRNTI\s*=\s*(\d+)", stripped)
            if nprnti_match:
                n_initial_parents = int(nprnti_match.group(1))
            continue
        if "RESOLVED LEVEL INDEXING" in stripped:
            section = "levels"
            continue
        if "SHELL INDEXING" in stripped:
            section = "nlshell"
            continue
        parent_start = re.match(r"^PRTI=\s*(\d+)", stripped)
        if parent_start:
            flush_entry()
            section = "rates"
            parent_id = int(parent_start.group(1))
            active_store = rate_records.setdefault(parent_id, [])
            continue
        if re.match(r"^PRTF=\s*(\d+)", stripped):
            flush_entry()
            active_store = None
            continue
        if section == "rates" and stripped in ("ILREP", "INREP"):
            flush_entry()
            active_store = None
            continue
        if stripped.startswith("T(K)"):
            flush_entry()
            total_rows: list[list[float]] = []
            while idx < n_lines:
                nums = _SCI_FLOAT_RE.findall(lines[idx])
                if not nums:
                    if lines[idx].strip().startswith("----"):
                        idx += 1
                        continue
                    break
                total_rows.append([float(val) for val in nums])
                idx += 1
            if total_rows:
                totals = pd.DataFrame(total_rows)
                totals.columns = ["T"] + [f"parent_{k}" for k in range(1, totals.shape[1])]
            continue

        if section == "parents":
            match = _RECOMB_PARENT_RE.match(raw_line)
            if match:
                parent_rows.append(
                    {
                        "idx": int(match.group(1)),
                        "config": match.group(2).strip(),
                        "spin_mult": int(match.group(3)),
                        "L": -1 if match.group(4) == "*" else int(match.group(4)),
                        "twoJ": int(round(2.0 * float(match.group(5)))),
                        "energy_cm_inv": float(match.group(6)),
                    }
                )
        elif section == "levels":
            match = _RECOMB_LEVEL_RE.match(raw_line)
            if match:
                level_rows.append(
                    {
                        "idx": int(match.group(1)),
                        "config": match.group(3).strip(),
                        "spin_mult": int(match.group(4)),
                        "L": -1 if match.group(5) == "*" else int(match.group(5)),
                        "twoJ": int(round(2.0 * float(match.group(6)))),
                        "energy_cm_inv": float(match.group(7)),
                        "calibrated": match.group(8) != "*",
                    }
                )
        elif section == "rates":
            if stripped.startswith("INDX TE="):
                temp_row_1 = [float(val) for val in _SCI_FLOAT_RE.findall(stripped)]
                temp_row_2 = [float(val) for val in _SCI_FLOAT_RE.findall(lines[idx])]
                idx += 1
                if temperatures_k is None:
                    temperatures_k = np.array(temp_row_1 + temp_row_2, dtype=np.float64)
                continue
            if stripped.startswith("----") or stripped.startswith("INDX"):
                continue
            floats = _SCI_FLOAT_RE.findall(raw_line)
            lead = re.match(r"^\s*(\d+)\s", raw_line)
            if lead and floats and active_store is not None:
                flush_entry()
                current_entry = [int(lead.group(1)), [float(val) for val in floats]]
            elif floats and current_entry is not None:
                current_entry[1].extend(float(val) for val in floats)

    flush_entry()
    parents = pd.DataFrame(parent_rows)
    levels = pd.DataFrame(level_rows)
    if len(parents) > 0:
        parents["parity"] = parents["config"].map(lambda c: config_parity(c, _L_LETTERS_ADAS))
    if len(levels) > 0:
        levels["parity"] = levels["config"].map(lambda c: config_parity(c, _L_LETTERS_ADAS))

    if temperatures_k is None:
        temperatures_k = np.zeros(0, dtype=np.float64)
    n_temps = len(temperatures_k)

    nlvl_header = 0
    for line in lines[:60]:
        match = re.search(r"NLVL\s*=\s*(\d+)", line)
        if match:
            nlvl_header = int(match.group(1))
            break
    max_record_idx = max(
        (rec_idx for recs in rate_records.values() for rec_idx, _ in recs),
        default=0,
    )
    n_resolved_levels = max(len(levels), max_record_idx, nlvl_header)

    resolved: dict[int, np.ndarray] = {}
    for parent_id, recs in rate_records.items():
        arr = np.zeros((n_resolved_levels, n_temps), dtype=np.float64)
        for rec_idx, vals in recs:
            arr[rec_idx - 1, : len(vals)] = vals[:n_temps]
        resolved[parent_id] = arr

    if n_initial_parents == 0:
        n_initial_parents = len(resolved)
    if len(resolved) < n_initial_parents:
        warnings.warn(
            f"ADAS recombination file {path_str!r} header declares NPRNTI={n_initial_parents} "
            f"recombining parents, but only {len(resolved)} resolved blocks were found "
            f"(file may be truncated).",
            stacklevel=2,
        )

    return ADASRecombinationData(
        path=path_str,
        parents=parents,
        n_initial_parents=n_initial_parents,
        levels=levels,
        temperatures_k=temperatures_k,
        resolved=resolved,
        totals=totals,
    )


@dataclass(frozen=True)
class PhotoionizationBlock:
    """One bound-level photoionization cross-section block from an ``x*.op``/``x*.dat`` file.
    """

    index: int
    spin_mult: int
    orbital_l: int
    parity: int
    j_value: float
    threshold_ryd: float
    energy_ryd: np.ndarray          # photon energy grid [Ry]
    sigma_mb: np.ndarray            # photoionization cross section [Mb]


def read_photoion_cross_sections(path: str | Path) -> list[PhotoionizationBlock]:
    """Parse Dougan (``x3837.op_*``) or Fernandez-Menchero (``x3938.dat``) PI blocks.

    Each block begins with a 7-column header ``i NZ NE iSLP 2J E_IP[Ry] N``,
    followed by ``N`` rows of ``(E_photon [Ry], sigma [Mb])``.
    """
    blocks: list[PhotoionizationBlock] = []
    with open(path, encoding="ISO-8859-1") as file_handle:
        while True:
            header_line = file_handle.readline()
            if not header_line:
                break
            header = header_line.split()
            if len(header) < 7:
                continue
            block_idx = int(header[0])
            islp = int(header[3])
            two_j = int(header[4])
            threshold_ryd = abs(float(header[5]))
            n_points = int(header[6])
            data = np.loadtxt(file_handle, max_rows=n_points, dtype=np.float64)
            data = np.atleast_2d(data)
            blocks.append(
                PhotoionizationBlock(
                    index=block_idx,
                    spin_mult=islp // 100,
                    orbital_l=(islp // 10) % 10,
                    parity=islp % 10,
                    j_value=two_j / 2.0,
                    threshold_ryd=threshold_ryd,
                    energy_ryd=data[:, 0],
                    sigma_mb=data[:, 1],
                )
            )
    return blocks


def read_ener_bridge(path: str | Path) -> pd.DataFrame:
    """Parse an ``ener_Y1.dat`` style level bridge table mapping PI blocks to NIST levels.
    I think these were in Luis-Fernandez Menchero's supplementary files.
    """
    l_map = {"S": 0, "P": 1, "D": 2, "F": 3, "G": 4, "H": 5, "I": 6}
    rows: list[dict] = []
    config = ""
    term = ""
    started = False
    row_re = re.compile(
        r"\s*(\d+)\s+([A-Za-z0-9.]+\s+)?([1-9][A-Za-z]o?\s+)?"
        r"(\d+)\s+(even|odd)\s+[\d.]+\s+[\d.-]+\s+([\d.]+)"
    )
    with open(path, encoding="ISO-8859-1") as file_handle:
        for line in file_handle:
            if line.strip().startswith("i Configuration"):
                started = True
                continue
            if not started or not line.strip():
                continue
            match = row_re.match(line)
            if not match:
                continue
            if match.group(2):
                config = match.group(2).strip()
            if match.group(3):
                term = match.group(3).strip()
            rows.append(
                {
                    "idx": int(match.group(1)),
                    "config": config,
                    "spin_mult": int(term[0]),
                    "L": l_map[term[1]],
                    "twoJ": 2 * int(match.group(4)),
                    "parity": 1 if match.group(5) == "odd" else 0,
                    "energy_cm_inv": float(match.group(6)),
                }
            )
    return pd.DataFrame(rows)


def read_ballance_caxout(
    path: str | Path,
    threshold_ev: float,
    start_at_threshold: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse the DW-CA ``caxout.<shell>`` collisional ionization file I got from Connor Ballance.

    Returns ``(energy_ev, sigma_cm2)`` with reduced energy ``u = E / I``
    multiplied by the level's exact ``threshold_ev``
    """
    with open(path, encoding="ISO-8859-1") as file_handle:
        tail_lines = file_handle.read().split("\n")[-39:]

    def parse_row(line: str) -> tuple[float, float] | None:
        nums = re.findall(r"[0-9.]+(?:[DEde][+-]?[0-9]+)?", line)
        if len(nums) < 3:
            return None
        return float(nums[0]), _parse_adas_float(nums[2])

    low_pairs = [row for line in tail_lines[1:15] if (row := parse_row(line)) is not None]
    high_pairs = [row for line in tail_lines[19:-1] if (row := parse_row(line)) is not None]
    low_u = {pair[0] for pair in low_pairs}
    merged = sorted(low_pairs + [pair for pair in high_pairs if pair[0] not in low_u])

    u_grid = np.array([pair[0] for pair in merged], dtype=np.float64)
    sigma_mb = np.array([pair[1] for pair in merged], dtype=np.float64)
    if start_at_threshold:
        u_grid = np.concatenate([[1.0], u_grid])
        sigma_mb = np.concatenate([[0.0], sigma_mb])
    return u_grid * threshold_ev, sigma_mb * 1.0e-18


def _clean_nist_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().strip('="').strip()


def read_nist_levels_tsv(path: str | Path) -> pd.DataFrame:
    """Parse a tab-separated NIST ASD level table (e.g. ``SrII_levels_NIST.csv``).
    """
    table = pd.read_csv(path, sep="\t", dtype=str).map(_clean_nist_cell)
    table = table[(table["Term"].str.len() > 0) & (table["Term"] != "Limit")]
    table = table[table["Level (cm-1)"] != ""]
    return pd.DataFrame(
        {
            "config": table["Configuration"].map(lambda c: c.split(".")[-1]),
            "term": table["Term"],
            "J": table["J"].map(lambda j: float(Fraction(j))),
            "g": table["g"].astype(int),
            "energy_cm_inv": table["Level (cm-1)"].astype(float),
        }
    ).reset_index(drop=True)


def read_nist_lines_csv(path: str | Path) -> pd.DataFrame:
    """Parse a comma-separated NIST ASD transition table (e.g. ``SrII_lines_NIST_all.csv``).
    """
    table = pd.read_csv(path, dtype=str).map(_clean_nist_cell)
    table = table[table["Aki(s^-1)"] != ""]
    return pd.DataFrame(
        {
            "lower_config": table["conf_i"].map(lambda c: c.split(".")[-1]),
            "lower_J": table["J_i"].map(lambda j: float(Fraction(j))),
            "upper_config": table["conf_k"].map(lambda c: c.split(".")[-1]),
            "upper_J": table["J_k"].map(lambda j: float(Fraction(j))),
            "einstein_a": table["Aki(s^-1)"].astype(float),
            "accuracy": table["Acc"],
            "line_type": table["Type"].replace("", "E1"),
            "wavelength_vac_nm": table["ritz_wl_vac(nm)"].astype(float),
        }
    ).reset_index(drop=True)


def read_recombination_csv(
    path: str | Path,
    rate_column: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a sorted ``(temperatures_k, alpha_cm3_s)`` table from a CSV file.
    I had some of these for Sr rates from Connor, where he had already convolved with a Maxwellin
    and computed total recombination rates.
    """
    data = np.loadtxt(path, skiprows=1, delimiter=",", dtype=np.float64)
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, rate_column]
