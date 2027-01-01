"""Unified TOML-driven loader for r-process kilonova :class:`Element` atoms.

Species file layouts and metadata live in ``rprocess_config.toml`` (read via
the standard library ``tomllib``). Adding a new r-process species (Zr, Te, Ce,
La, Nd) or swapping a CSV recombination table for an ADAS ``adf09``/``adf48``
file only edits ``rprocess_config.toml``.

Data-handling fixes applied by default
--------------------------------------
1. Belfast R-matrix PI blocks shift per level to NIST/``adf04`` thresholds.
2. Ballance DW-CA ``caxout`` energies scale by each level's exact IP.
3. ADAS ``adf09``/``adf48`` parent weights normalize only over active parents.
4. ``RecombinationTail`` subtracts only matched model-atom levels from ``ALFT``.
"""

from __future__ import annotations

import os
import tomllib
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from aragorn.atomic import element as el
from aragorn.atomic.data import adas_reader as adas
from aragorn.constants import C_LIGHT, EV_TO_ERG, H_PLANCK

_CM_INV_TO_EV = H_PLANCK * C_LIGHT / EV_TO_ERG
_RYDBERG_CM_INV = 109737.31568160
_RYDBERG_EV = 13.605693122994
_HZ_PER_EV = EV_TO_ERG / H_PLANCK
_MBARN_TO_CM2 = 1.0e-18
# Floor applied before taking log10(alpha) so zero DR rates at low T never yield -inf/NaN
_MIN_POSITIVE_RATE = 1.0e-300
_L_LETTERS = "SPDFGHIK"
_ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII")

_SPECIES_TOML = Path(__file__).with_name("rprocess_config.toml")
_DEFAULT_KN_DIR = (
    Path.home()
    / "Library/CloudStorage/OneDrive-UniversityofCopenhagen/Projects/kilonovae/atomic_data"
)


def load_species_registry(toml_path: str | Path | None = None) -> dict[str, dict]:
    """Load species configurations from ``rprocess_config.toml`` (or custom path)."""
    path = Path(toml_path) if toml_path is not None else _SPECIES_TOML
    with path.open("rb") as file_handle:
        return tomllib.load(file_handle)


def resolve_rprocess_data_dir(data_dir: str | Path | None = None) -> Path:
    """Locate the local r-process ``atomic_data/`` directory."""
    raw = data_dir or os.environ.get("ARAGORN_KN_DATA_DIR")
    if raw is None and (env_root := os.environ.get("ARAGORN_DATA_DIR")):
        raw = Path(env_root) / "kilonova"
    path = Path(raw).expanduser() if raw else _DEFAULT_KN_DIR
    if path.is_dir():
        return path
    raise FileNotFoundError(
        f"r-process atomic_data directory not found at {path}. Set ARAGORN_KN_DATA_DIR."
    )


def rebin_photoionization(
    frequency_hz: np.ndarray,
    sigma_cm2: np.ndarray,
    *,
    n_points: int = 500,
    n_near_edge: int = 180,
    near_edge_ratio: float = 1.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Integral-preserving rebinning of a dense Belfast R-matrix photoionization grid.

    Uses cumulative trapezoidal bin averages so narrow autoionizing resonances
    retain their true integrated area when shrinking 100k-point R-matrix tables
    down to ``n_points`` for GPU quadrature.
    """
    freq = np.asarray(frequency_hz)
    sigma = np.asarray(sigma_cm2)
    if freq.size <= n_points:
        return freq, sigma

    nu_min, nu_max = float(freq[0]), float(freq[-1])
    nu_mid = min(nu_min * near_edge_ratio, nu_max)
    if nu_mid <= nu_min * 1.001 or n_near_edge >= n_points - 2:
        edges = np.geomspace(nu_min, nu_max, n_points)
    else:
        near = np.geomspace(nu_min, nu_mid, n_near_edge, endpoint=False)
        edges = np.concatenate([near, np.geomspace(nu_mid, nu_max, n_points - n_near_edge)])

    cumulative_area = np.zeros_like(freq)
    cumulative_area[1:] = np.cumsum(0.5 * (sigma[1:] + sigma[:-1]) * np.diff(freq))
    bounds = np.concatenate([[nu_min], 0.5 * (edges[:-1] + edges[1:]), [nu_max]])
    widths = np.diff(bounds)
    area_per_bin = np.diff(np.interp(bounds, freq, cumulative_area))
    avg_sigma = np.where(widths > 0.0, area_per_bin / widths, sigma[0])
    avg_sigma[0] = sigma[0]
    return edges, np.maximum(avg_sigma, 0.0)


def _pad_rows(rows: list[np.ndarray]) -> np.ndarray:
    max_width = max(len(row) for row in rows)
    return np.stack([np.concatenate([row, np.full(max_width - len(row), row[-1])]) for row in rows])


def _safe_log10(values: np.ndarray) -> np.ndarray:
    return np.log10(np.maximum(values, _MIN_POSITIVE_RATE))


def _active_parents(recomb: adas.ADASRecombinationData):
    """Return ``(active_ids, parent_energy_ev, parent_g)`` only for parents with rates."""
    active_ids = sorted(recomb.resolved.keys())
    if len(recomb.parents) == 0 or not active_ids:
        return [1], np.zeros(1), np.ones(1)
    parents_by_idx = recomb.parents.set_index("idx")
    kept_ids = [parent_id for parent_id in active_ids if parent_id in parents_by_idx.index]
    if not kept_ids:
        return [1], np.zeros(1), np.ones(1)
    parent_energy_ev = np.array(
        [float(parents_by_idx.loc[pid, "energy_cm_inv"]) * _CM_INV_TO_EV for pid in kept_ids]
    )
    parent_g = np.array([float(parents_by_idx.loc[pid, "twoJ"]) + 1.0 for pid in kept_ids])
    return kept_ids, parent_energy_ev, parent_g


def _csv_recomb_table(
    temps_k, alpha, source_indices, target_indices, scale
) -> el.RecombinationTable:
    return el.RecombinationTable(
        source_idx=np.array(source_indices, int),
        target_idx=np.array(target_indices, int),
        scale=np.asarray(scale),
        group_of_channel=np.zeros(len(source_indices), int),
        parent_energy_ev=np.zeros(1),
        parent_g=np.ones(1),
        log10_temperature_k=np.log10(temps_k),
        table=alpha[None, None, :],
        group_of_row=np.zeros(1, int),
        n_groups=1,
        log_interpolation=False,
        is_dielectronic=False,
    )


def _adas_total_table(
    recomb: adas.ADASRecombinationData, source_indices, target_indices, *, is_dielectronic: bool
) -> el.RecombinationTable:
    active_ids, parent_energy_ev, parent_g = _active_parents(recomb)
    has_all_totals = recomb.totals is not None and all(
        f"parent_{pid}" in recomb.totals.columns for pid in active_ids
    )
    if has_all_totals:
        temps_k = recomb.totals["T"].to_numpy()
        parent_rows = []
        for parent_id in active_ids:
            rates = recomb.totals[f"parent_{parent_id}"].to_numpy()
            parent_rows.append(_safe_log10(rates)[None, :])
        table = np.stack(parent_rows)
        group_of_row = np.zeros(1, int)
    else:
        temps_k = recomb.temperatures_k
        table = np.stack([_safe_log10(recomb.resolved[pid]) for pid in active_ids])
        group_of_row = np.zeros(table.shape[1], int)

    return el.RecombinationTable(
        source_idx=np.array(source_indices, int),
        target_idx=np.array(target_indices, int),
        scale=np.ones(len(source_indices)),
        group_of_channel=np.zeros(len(source_indices), int),
        parent_energy_ev=parent_energy_ev,
        parent_g=parent_g,
        log10_temperature_k=np.log10(temps_k),
        table=table,
        group_of_row=group_of_row,
        n_groups=1,
        log_interpolation=True,
        is_dielectronic=is_dielectronic,
    )


def _crossmatch_adas_levels(
    adf04_levels: pd.DataFrame,
    recomb_levels: pd.DataFrame,
    *,
    max_energy_cm_inv: float,
    max_diff_cm_inv: float = 8000.0,
) -> list[tuple[int, int]]:
    """Match bound ADAS levels (below IP) to ``adf04`` levels by ``(2J, parity, energy)``."""
    bound_levels = recomb_levels[recomb_levels["energy_cm_inv"] < max_energy_cm_inv]
    used_rows, matches = set(), []
    for adf_idx, row in adf04_levels.iterrows():
        candidates = bound_levels[bound_levels["twoJ"] == int(round(2.0 * float(row["J"])))]
        if row["parity"] is not None:
            same_parity = candidates[candidates["parity"] == row["parity"]]
            if len(same_parity) > 0:
                candidates = same_parity
        if len(candidates) == 0:
            continue
        energy_diffs = np.abs(
            candidates["energy_cm_inv"].to_numpy() - float(row["energy_cm_inv"])
        )
        for pos in np.argsort(energy_diffs):
            if energy_diffs[pos] > max_diff_cm_inv:
                break
            recomb_row = int(candidates.iloc[pos]["idx"]) - 1
            if recomb_row not in used_rows:
                used_rows.add(recomb_row)
                matches.append((int(adf_idx), recomb_row))
                break
    return matches


def _adas_resolved_and_tail(
    recomb: adas.ADASRecombinationData,
    matches: list[tuple[int, int]],
    source_state: int,
    stage_offset: int,
    tail_target: int,
    *,
    is_dielectronic: bool,
) -> tuple[el.RecombinationTable, el.RecombinationTail | None]:
    active_ids, parent_energy_ev, parent_g = _active_parents(recomb)
    temps_k = recomb.temperatures_k
    target_indices = [adf_idx + stage_offset for adf_idx, _ in matches]
    matched_rows = [recomb_row for _, recomb_row in matches]
    table = np.stack([_safe_log10(recomb.resolved[pid][matched_rows, :]) for pid in active_ids])
    group_indices = np.arange(len(target_indices))

    resolved = el.RecombinationTable(
        source_idx=np.full(len(target_indices), source_state, int),
        target_idx=np.array(target_indices, int),
        scale=np.ones(len(target_indices)),
        group_of_channel=group_indices,
        parent_energy_ev=parent_energy_ev,
        parent_g=parent_g,
        log10_temperature_k=np.log10(temps_k),
        table=table,
        group_of_row=group_indices,
        n_groups=len(target_indices),
        log_interpolation=True,
        is_dielectronic=is_dielectronic,
    )
    has_all_totals = recomb.totals is not None and all(
        f"parent_{pid}" in recomb.totals.columns for pid in active_ids
    )
    if not has_all_totals:
        return resolved, None

    total_temps_k = recomb.totals["T"].to_numpy()
    total_rows = []
    for parent_id in active_ids:
        rates = recomb.totals[f"parent_{parent_id}"].to_numpy()
        total_rows.append(_safe_log10(rates))

    tail = el.RecombinationTail(
        source_idx=np.array([source_state], int),
        target_idx=np.array([tail_target], int),
        parent_energy_ev=parent_energy_ev,
        parent_g=parent_g,
        log10_temperature_total=np.log10(total_temps_k),
        log10_alpha_total=np.stack(total_rows),
        log10_temperature_res=np.log10(temps_k),
        log10_alpha_resolved=table,
    )
    return resolved, tail


def _load_levels(root: Path, config: dict, n_levels: int | None):
    """Read ``adf04`` levels and apply optional NIST energy and Einstein-A overrides."""
    adf04 = adas.read_adf04(root / config["adf04"])
    cap = config.get("default_n_levels") if n_levels is None else n_levels
    levels = (adf04.levels.iloc[:cap] if cap is not None else adf04.levels).copy()
    levels = levels.reset_index(drop=True)

    if config.get("nist_levels"):
        nist_levels = adas.read_nist_levels_tsv(root / config["nist_levels"])
        nist_energy_map = {
            (str(cfg), float(j_val)): float(energy)
            for cfg, j_val, energy in zip(
                nist_levels["config"],
                nist_levels["J"],
                nist_levels["energy_cm_inv"],
                strict=True,
            )
        }
        levels["energy_cm_inv"] = [
            nist_energy_map[(str(cfg), float(j_val))]
            for cfg, j_val in zip(levels["config"], levels["J"], strict=True)
        ]

    nist_a_values = None
    if config.get("nist_lines"):
        nist_lines = adas.read_nist_lines_csv(root / config["nist_lines"])
        nist_a_values = {
            ((str(lo_cfg), float(lo_j)), (str(up_cfg), float(up_j))): float(a_val)
            for lo_cfg, lo_j, up_cfg, up_j, a_val in zip(
                nist_lines["lower_config"],
                nist_lines["lower_J"],
                nist_lines["upper_config"],
                nist_lines["upper_J"],
                nist_lines["einstein_a"],
                strict=True,
            )
        }
    return adf04, levels, nist_a_values


def _build_stage_layout(symbol: str, config: dict, levels: pd.DataFrame) -> dict:
    """Concatenate ascending ion stages around the resolved ``adf04`` stage."""
    ion_energies_ev = tuple(config["ion_energies_ev"])
    n_stages = len(ion_energies_ev) + 1
    resolved_stage = config.get("resolved_stage", 1)
    stage_names = tuple(f"{symbol} {_ROMAN[charge]}" for charge in range(n_stages))
    stage_label = stage_names[resolved_stage]
    resolved_energy_ev = levels["energy_cm_inv"].to_numpy() * _CM_INV_TO_EV
    resolved_g = levels["g"].to_numpy()

    if config.get("nist_levels"):
        resolved_names = [
            f"{stage_label} {cfg} {int(mult)}{_L_LETTERS[int(orb_l)]}"
            f"{'*' if int(orb_l) % 2 else ''} {Fraction(float(j_val)).limit_denominator()}"
            for cfg, mult, orb_l, j_val in zip(
                levels["config"], levels["spin_mult"], levels["L"], levels["J"], strict=True
            )
        ]
    else:
        resolved_names = [
            f"{stage_label} {row['config']} J={row['J']}" for _, row in levels.iterrows()
        ]

    offsets, state_names, stage_of_state, energy_parts, g_parts = [0], [], [], [], []
    for stage_idx in range(n_stages):
        if stage_idx == resolved_stage:
            state_names.extend(resolved_names)
            stage_of_state.extend([stage_idx] * len(levels))
            energy_parts.append(resolved_energy_ev)
            g_parts.append(resolved_g)
            offsets.append(offsets[-1] + len(levels))
        else:
            state_names.append(f"{stage_names[stage_idx]} ground")
            stage_of_state.append(stage_idx)
            energy_parts.append(np.array([0.0]))
            g_parts.append(np.array([1.0]))
            offsets.append(offsets[-1] + 1)

    next_stage_idx = offsets[resolved_stage + 1] if resolved_stage + 1 < n_stages else None
    return {
        "ion_energies_ev": ion_energies_ev,
        "n_stages": n_stages,
        "resolved_stage": resolved_stage,
        "resolved_offset": offsets[resolved_stage],
        "next_stage_idx": next_stage_idx,
        "stage_names": stage_names,
        "offsets": offsets,
        "state_names": tuple(state_names),
        "stage_of_state": stage_of_state,
        "energy_ev": np.concatenate(energy_parts),
        "statistical_weight": np.concatenate(g_parts),
        "stage_states": [list(range(offsets[k], offsets[k + 1])) for k in range(n_stages)],
    }


def _build_lines_and_collisions(
    adf04: adas.ADF04Data,
    levels: pd.DataFrame,
    stage_offset: int,
    nist_a_values: dict | None,
    *,
    a_values_mode: str,
    include_forbidden: bool,
) -> tuple[el.LineList, el.CollisionList]:
    """Build bound-bound ``LineList`` and tabulated ``CollisionList`` from ``adf04``."""
    n_levels = len(levels)
    energy_cm_inv = levels["energy_cm_inv"].to_numpy()
    weights_g = levels["g"].to_numpy()
    parities = levels["L"].to_numpy(int) % 2
    j_values = levels["J"].to_numpy()
    level_keys = [
        (str(cfg), float(j_val)) for cfg, j_val in zip(levels["config"], levels["J"], strict=True)
    ]

    # Deduplicate transitions keeping the last row (avoids double-counting duplicate adf04 rows)
    pair_upsilon, pair_einstein_a = {}, {}
    for row_idx in range(len(adf04.upper_idx)):
        low_idx = int(adf04.lower_idx[row_idx])
        up_idx = int(adf04.upper_idx[row_idx])
        if low_idx < n_levels and up_idx < n_levels:
            pair_upsilon[(low_idx, up_idx)] = adf04.upsilon[row_idx]
            if adf04.einstein_a[row_idx] > 0.0:
                pair_einstein_a[(low_idx, up_idx)] = float(adf04.einstein_a[row_idx])

    line_lower, line_upper, line_a, line_f, line_wavelength = [], [], [], [], []
    coll_lower, coll_upper, coll_upsilon = [], [], []

    for (low_idx, up_idx), upsilon_row in pair_upsilon.items():
        coll_lower.append(low_idx + stage_offset)
        coll_upper.append(up_idx + stage_offset)
        coll_upsilon.append(upsilon_row)

        delta_e_cm = energy_cm_inv[up_idx] - energy_cm_inv[low_idx]
        if delta_e_cm <= 0.0:
            continue
        a_adf04 = pair_einstein_a.get((low_idx, up_idx), 0.0)
        a_nist = (
            nist_a_values.get((level_keys[low_idx], level_keys[up_idx])) if nist_a_values else None
        )
        if a_values_mode == "nist-override":
            a_chosen = a_nist if a_nist is not None else a_adf04
        elif a_values_mode == "m24":
            a_chosen = a_adf04
        elif a_values_mode == "nist-only":
            a_chosen = a_nist or 0.0
        else:
            raise ValueError(f"Unknown a_values mode: {a_values_mode!r}")

        is_e1 = (parities[up_idx] != parities[low_idx]) and (
            abs(j_values[up_idx] - j_values[low_idx]) <= 1.0
        )
        if a_chosen > 0.0 and (include_forbidden or is_e1):
            wavelength_ang = 1.0e8 / delta_e_cm
            f_lu = (
                1.4991938e-16
                * (weights_g[up_idx] / weights_g[low_idx])
                * (wavelength_ang**2)
                * a_chosen
            )
            line_lower.append(low_idx + stage_offset)
            line_upper.append(up_idx + stage_offset)
            line_a.append(a_chosen)
            line_f.append(f_lu)
            line_wavelength.append(wavelength_ang)

    lines = el.LineList(
        lower_idx=np.array(line_lower, int),
        upper_idx=np.array(line_upper, int),
        einstein_a_s1=np.array(line_a),
        oscillator_strength=np.array(line_f),
        wavelength_angstrom=np.array(line_wavelength),
    )
    collisions = el.CollisionList(
        lower_idx=np.array(coll_lower, int),
        upper_idx=np.array(coll_upper, int),
        temperatures_k=adf04.temperatures_k,
        upsilon=np.vstack(coll_upsilon),
    )
    return lines, collisions


def _match_rmatrix_pi(
    levels: pd.DataFrame,
    ip_cm_inv: float,
    blocks: list[adas.PhotoionizationBlock],
    bridge: pd.DataFrame | None,
    *,
    threshold_mode: str,
    n_points: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Map Belfast R-matrix PI blocks onto ``adf04`` levels (bridged or direct)."""
    energy_cm_inv = levels["energy_cm_inv"].to_numpy()
    matched, used_levels = {}, set()
    bridge_by_idx = bridge.set_index("idx") if bridge is not None else None

    for block in blocks:
        if bridge_by_idx is not None:
            if block.index not in bridge_by_idx.index:
                continue
            bridge_row = bridge_by_idx.loc[block.index]
            candidates = levels[np.isclose(levels["J"].to_numpy(), float(bridge_row["twoJ"]) / 2.0)]
            same_parity = candidates[candidates["parity"] == int(bridge_row["parity"])]
            if len(same_parity) > 0:
                candidates = same_parity
            if len(candidates) == 0:
                continue
            energy_diffs = np.abs(
                candidates["energy_cm_inv"].to_numpy() - float(bridge_row["energy_cm_inv"])
            )
            chosen_level = None
            for pos in np.argsort(energy_diffs):
                if energy_diffs[pos] > 2000.0:
                    break
                candidate_idx = int(candidates.index[pos])
                if candidate_idx not in used_levels:
                    chosen_level = candidate_idx
                    break
            if chosen_level is None:
                continue
            energy_ryd = block.energy_ryd.copy()
        else:
            candidates = levels[(levels["L"] == block.orbital_l) & (levels["J"] == block.j_value)]
            if len(candidates) == 0:
                continue
            candidate_indices = candidates.index.to_numpy()
            nist_threshold_ryd = (ip_cm_inv - energy_cm_inv[candidate_indices]) / _RYDBERG_CM_INV
            best_pos = int(np.argmin(np.abs(nist_threshold_ryd - block.threshold_ryd)))
            if abs(nist_threshold_ryd[best_pos] - block.threshold_ryd) > 3.0e-3:
                continue
            chosen_level = int(candidate_indices[best_pos])
            energy_ryd = block.energy_ryd.copy()
            if threshold_mode == "shift":
                energy_ryd -= energy_ryd[0] - nist_threshold_ryd[best_pos]
            elif threshold_mode == "rescale":
                energy_ryd *= 8.107e-1 / 8.608e-1
            elif threshold_mode != "none":
                raise ValueError(f"Unknown pi_threshold_mode: {threshold_mode!r}")

        used_levels.add(chosen_level)
        matched[chosen_level] = rebin_photoionization(
            energy_ryd * _RYDBERG_EV * _HZ_PER_EV, block.sigma_mb * _MBARN_TO_CM2, n_points=n_points
        )
    return matched


def _build_photoionization(
    root: Path,
    config: dict,
    levels: pd.DataFrame,
    layout: dict,
    *,
    mode: str,
    threshold_mode: str,
    n_points: int,
) -> tuple[el.PhotoionizationTable | None, tuple[int, int, int, float | None]]:
    """Build Belfast R-matrix + optional Kramers hydrogenic photoionization table."""
    resolved_stage = layout["resolved_stage"]
    stage_offset = layout["resolved_offset"]
    next_stage_idx = layout["next_stage_idx"]
    ip_ev = layout["ion_energies_ev"][resolved_stage]
    energy_ev = levels["energy_cm_inv"].to_numpy() * _CM_INV_TO_EV
    thresholds_ev = ip_ev - energy_ev

    matched_pi = {}
    if "tabulated" in mode and config.get("pi_file"):
        blocks = adas.read_photoion_cross_sections(root / config["pi_file"])
        if config.get("pi_max_blocks") is not None:
            blocks = blocks[: config["pi_max_blocks"]]
        bridge = (
            adas.read_ener_bridge(root / config["pi_bridge"]) if config.get("pi_bridge") else None
        )
        matched_pi = _match_rmatrix_pi(
            levels,
            ip_ev / _CM_INV_TO_EV,
            blocks,
            bridge,
            threshold_mode=threshold_mode,
            n_points=n_points,
        )

    lower_indices, route_thresholds, freq_rows, sigma_rows = [], [], [], []
    n_tabulated = n_hydrogenic = n_missing = 0
    lowest_missing_ev = None

    for level_idx in range(len(levels)):
        if level_idx in matched_pi and mode in ("tabulated", "tabulated+hydrogenic"):
            freq_hz, sigma_cm2 = matched_pi[level_idx]
            n_tabulated += 1
        elif mode in ("tabulated+hydrogenic", "hydrogenic"):
            freq_hz, sigma_cm2 = el.hydrogenic_photoionization(
                float(thresholds_ev[level_idx]),
                float(resolved_stage + 1),
                n_points=min(n_points, 200),
            )
            n_hydrogenic += 1
        else:
            n_missing += 1
            if lowest_missing_ev is None:
                lowest_missing_ev = float(energy_ev[level_idx])
            continue
        lower_indices.append(level_idx + stage_offset)
        route_thresholds.append(float(thresholds_ev[level_idx]))
        freq_rows.append(freq_hz)
        sigma_rows.append(sigma_cm2)

    table = (
        el.PhotoionizationTable(
            lower_idx=np.array(lower_indices, int),
            upper_idx=np.full(len(lower_indices), next_stage_idx, int),
            threshold_ev=np.array(route_thresholds),
            frequency_hz=_pad_rows(freq_rows),
            sigma_cm2=_pad_rows(sigma_rows),
            use_milne_rr=False,
        )
        if lower_indices and next_stage_idx is not None
        else None
    )
    return table, (n_tabulated, n_hydrogenic, n_missing, lowest_missing_ev)


def _build_collisional_ionization(
    root: Path, config: dict, levels: pd.DataFrame, layout: dict, *, mode: str
) -> el.CollisionalIonizationTable | None:
    """Build Ballance DW-CA ``caxout`` + Lotz (1968) collisional ionization table."""
    next_stage_idx = layout["next_stage_idx"]
    if mode == "none" or next_stage_idx is None:
        return None

    stage_offset = layout["resolved_offset"]
    ip_ev = layout["ion_energies_ev"][layout["resolved_stage"]]
    thresholds_ev = ip_ev - levels["energy_cm_inv"].to_numpy() * _CM_INV_TO_EV
    ci_dir = (root / config["ci_dir"]) if config.get("ci_dir") else None

    lower_indices, energy_rows, sigma_rows = [], [], []
    for level_idx in range(len(levels)):
        caxout_path = (ci_dir / f"caxout.{levels.loc[level_idx, 'config']}") if ci_dir else None
        if mode == "legacy":
            if caxout_path is None or not caxout_path.is_file():
                continue
            energy_ev, sigma_cm2 = adas.read_ballance_caxout(
                caxout_path, 10.93, start_at_threshold=False
            )
        elif mode == "tabulated+lotz" and caxout_path is not None and caxout_path.is_file():
            energy_ev, sigma_cm2 = adas.read_ballance_caxout(
                caxout_path, float(thresholds_ev[level_idx]), start_at_threshold=True
            )
        elif mode in ("tabulated+lotz", "lotz"):
            energy_ev, sigma_cm2 = el.lotz_collisional_ionization(float(thresholds_ev[level_idx]))
        else:
            raise ValueError(f"Unknown collisional_ionization mode: {mode!r}")
        lower_indices.append(level_idx + stage_offset)
        energy_rows.append(energy_ev)
        sigma_rows.append(sigma_cm2)

    if not lower_indices:
        return None
    return el.CollisionalIonizationTable(
        sigma_lower_idx=np.array(lower_indices, int),
        sigma_upper_idx=np.full(len(lower_indices), next_stage_idx, int),
        sigma_energy_ev=_pad_rows(energy_rows),
        sigma_cm2=_pad_rows(sigma_rows),
    )


def _build_recombination(
    root: Path,
    config: dict,
    levels: pd.DataFrame,
    layout: dict,
    *,
    mode: str | None,
    tail_target: str,
) -> tuple[tuple[el.RecombinationTable, ...], tuple[el.RecombinationTail, ...], list[str], str]:
    """Build CSV and ADAS ``adf09``/``adf48`` recombination tables and high-n tails."""
    offsets, stage_states = layout["offsets"], layout["stage_states"]
    resolved_stage = layout["resolved_stage"]
    stage_offset = layout["resolved_offset"]
    next_stage_idx = layout["next_stage_idx"]
    ip_cm_inv = layout["ion_energies_ev"][resolved_stage] / _CM_INV_TO_EV
    weights_g = levels["g"].to_numpy()

    tables, tails, notes = [], [], []
    for kind, src_stage, tgt_stage, rel_path, extra in config.get("recomb_other", ()):
        source_states = stage_states[src_stage]
        target_states = [offsets[tgt_stage]] * len(source_states)
        if kind == "csv":
            temps_k, alpha = adas.read_recombination_csv(root / rel_path, rate_column=extra)
            tables.append(
                _csv_recomb_table(
                    temps_k, alpha, source_states, target_states, np.ones(len(source_states))
                )
            )
        else:
            parsed = adas.read_adas_recomb(root / rel_path)
            if len(parsed.resolved) < parsed.n_initial_parents:
                notes.append(
                    f"{Path(rel_path).name} truncated "
                    f"({len(parsed.resolved)}/{parsed.n_initial_parents} parents)"
                )
            tables.append(
                _adas_total_table(parsed, source_states, target_states, is_dielectronic=extra)
            )

    rec_mode = mode or config.get("default_recomb_mode", "none")
    if next_stage_idx is not None and rec_mode != "none":
        if rec_mode in ("total_g", "ground"):
            rel_path, rate_column = config["recomb_resolved_csv"]
            temps_k, alpha = adas.read_recombination_csv(root / rel_path, rate_column=rate_column)
            targets = stage_states[resolved_stage] if rec_mode == "total_g" else [stage_offset]
            weights = (weights_g / np.sum(weights_g)) if rec_mode == "total_g" else np.ones(1)
            tables.append(
                _csv_recomb_table(temps_k, alpha, [next_stage_idx] * len(targets), targets, weights)
            )
        elif rec_mode == "adas_resolved":
            tail_idx = stage_offset if tail_target == "ground" else (stage_offset + len(levels) - 1)
            for rel_path, is_dielectronic in config.get("recomb_resolved_adas", ()):
                parsed = adas.read_adas_recomb(root / rel_path)
                matches = _crossmatch_adas_levels(
                    levels, parsed.levels, max_energy_cm_inv=ip_cm_inv
                )
                table, tail = _adas_resolved_and_tail(
                    parsed,
                    matches,
                    next_stage_idx,
                    stage_offset,
                    tail_idx,
                    is_dielectronic=is_dielectronic,
                )
                tables.append(table)
                if tail is not None:
                    tails.append(tail)
        else:
            raise ValueError(f"Unknown recombination_mode: {rec_mode!r}")

    return tuple(tables), tuple(tails), notes, rec_mode


def _build_nonthermal(config: dict, layout: dict) -> el.NonThermalTable | None:
    work_per_ion = config.get("work_per_ion_ev")
    if not work_per_ion:
        return None
    lower_indices, upper_indices, work_values = [], [], []
    for stage_idx in range(layout["n_stages"] - 1):
        states = layout["stage_states"][stage_idx]
        lower_indices.extend(states)
        upper_indices.extend([layout["offsets"][stage_idx + 1]] * len(states))
        work_values.extend([work_per_ion[stage_idx]] * len(states))
    return el.NonThermalTable(
        lower_idx=np.array(lower_indices, int),
        upper_idx=np.array(upper_indices, int),
        work_per_ion_ev=np.array(work_values),
    )


def load_rprocess_element(
    symbol: str,
    data_dir: str | Path | None = None,
    *,
    n_levels: int | None = None,
    a_values: str = "nist-override",
    photoionization: str = "tabulated+hydrogenic",
    pi_threshold_mode: str = "shift",
    n_pi_points: int = 500,
    collisional_ionization: str = "tabulated+lotz",
    recombination_mode: str | None = None,
    tail_target: str = "ground",
    include_forbidden: bool = True,
    species_toml: str | Path | None = None,
    species_config: dict | None = None,
) -> el.Element:
    """Build a multi-ion r-process :class:`Element` from ``rprocess_config.toml``."""
    config = (
        species_config
        if species_config is not None
        else load_species_registry(species_toml)[symbol]
    )
    root = resolve_rprocess_data_dir(data_dir)

    adf04, levels, nist_a_values = _load_levels(root, config, n_levels)
    layout = _build_stage_layout(symbol, config, levels)
    resolved_stage = layout["resolved_stage"]

    lines, collisions = _build_lines_and_collisions(
        adf04,
        levels,
        layout["resolved_offset"],
        nist_a_values,
        a_values_mode=a_values,
        include_forbidden=include_forbidden,
    )
    pi_table, (n_pi_tab, n_pi_hyd, n_pi_miss, lowest_missing_ev) = _build_photoionization(
        root,
        config,
        levels,
        layout,
        mode=photoionization,
        threshold_mode=pi_threshold_mode,
        n_points=n_pi_points,
    )
    ci_table = _build_collisional_ionization(
        root, config, levels, layout, mode=collisional_ionization
    )
    recomb_tables, recomb_tails, notes, rec_mode = _build_recombination(
        root, config, levels, layout, mode=recombination_mode, tail_target=tail_target
    )
    nonthermal = _build_nonthermal(config, layout)

    ion_summaries = [
        el.IonDataSummary(
            stage_name=name,
            n_levels=len(levels),
            n_lines=lines.n_lines,
            n_coll_tabulated=int(collisions.lower_idx.shape[0]),
            n_pi_tabulated=n_pi_tab,
            n_pi_hydrogenic=n_pi_hyd,
            n_pi_missing=n_pi_miss,
            lowest_missing_pi_ev=lowest_missing_ev,
            pi_source=photoionization,
            recomb_source=rec_mode,
            ci_source=collisional_ionization,
            notes=tuple(notes),
        )
        if stage_idx == resolved_stage
        else el.IonDataSummary(stage_name=name, n_levels=1, n_lines=0, notes=("lumped ground",))
        for stage_idx, name in enumerate(layout["stage_names"])
    ]

    stage_array = np.array(layout["stage_of_state"], dtype=np.int32)
    element = el.Element(
        symbol=symbol,
        atomic_number=config["atomic_number"],
        atomic_mass_amu=config["atomic_mass_amu"],
        stage_names=layout["stage_names"],
        stage_charges=tuple(range(layout["n_stages"])),
        stage_offsets=tuple(layout["offsets"]),
        state_names=layout["state_names"],
        stage_of_state=stage_array,
        charge_of_state=stage_array,
        energy_ev=layout["energy_ev"],
        ion_energy_ev=np.array(layout["ion_energies_ev"]),
        statistical_weight=layout["statistical_weight"],
        lines=lines,
        collisions=collisions,
        photoionization=pi_table,
        recombination_tables=recomb_tables,
        recombination_tails=recomb_tails,
        collisional_ionization=ci_table,
        nonthermal=nonthermal,
        summary=el.AtomicDataSummary(
            symbol, config.get("dataset_label", config["adf04"]), tuple(ion_summaries)
        ),
    )
    return jax.tree.map(jnp.asarray, element)
