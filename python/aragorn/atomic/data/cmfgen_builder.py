"""Build unified multi-ion :class:`Element` atoms from CMFGEN atomic data files."""

from __future__ import annotations

import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from aragorn.atomic import element as el
from aragorn.atomic.data import cmfgen_reader as cmf
from aragorn.constants import C_LIGHT, EV_TO_ERG, H_PLANCK

_CM_INV_TO_EV = H_PLANCK * C_LIGHT / EV_TO_ERG
_RYDBERG_CM_INV = 109737.31568160
_MBARN_TO_CM2 = 1.0e-18
_ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
_PARITY_RE = re.compile(r"\d[A-Z]([eo])$")

# symbol -> (CMFGEN directory, atomic number Z, atomic mass [amu])
_ELEMENTS: dict[str, tuple[str, int, float]] = {
    "H": ("HYD", 1, 1.00794),
    "He": ("HE", 2, 4.002602),
    "C": ("CARB", 6, 12.011),
    "N": ("NIT", 7, 14.007),
    "O": ("OXY", 8, 15.999),
    "Ne": ("NEON", 10, 20.1797),
    "Na": ("NA", 11, 22.98977),
    "Mg": ("MG", 12, 24.305),
    "Al": ("AL", 13, 26.98154),
    "Si": ("SIL", 14, 28.085),
    "S": ("SUL", 16, 32.06),
    "Ar": ("ARG", 18, 39.948),
    "Ca": ("CA", 20, 40.078),
    "Ti": ("TIT", 22, 47.867),
    "Cr": ("CHRO", 24, 51.9961),
    "Mn": ("MAN", 25, 54.93804),
    "Fe": ("FE", 26, 55.845),
    "Co": ("COB", 27, 58.93319),
    "Ni": ("NICK", 28, 58.6934),
    "Ba": ("BAR", 56, 137.327),
}

# H and He live in fixed dated subdirectories with custom filenames in CMFGEN
_SPECIAL_PATHS = {
    ("H", 0): ("HYD/I/18oct00", "hiosc_a4.dat", "hicol_a4.dat", ("hiphot.dat",)),
    ("He", 0): ("HE/I/15jul15", "hei_osc", "heicol.dat", ("phot_hei",)),
    ("He", 1): ("HE/II/5dec96", "he2_osc.dat", "he2col.dat", ("he2phot.dat",)),
}

# Spontaneous two-photon decays: (symbol, charge, lower_label, upper_label, A_eff [s^-1])
_TWO_PHOTON = (
    ("H", 0, "1___", "2s_2Se", 8.2249),
    ("He", 0, "1s2_1Se", "1s_2s_1Se", 51.02),
    ("He", 1, "1___", "2___", 526.5 * (2.0 / 8.0)),  # n=2 unsplit in he2_osc
)


def resolve_cmfgen_root(data_dir: str | Path | None = None) -> Path:
    """Locate the CMFGEN ``atomic/`` directory from ``data_dir``, env vars, or default."""
    raw = data_dir or os.environ.get("ARAGORN_CMFGEN_DIR")
    if raw is None and (env_root := os.environ.get("ARAGORN_DATA_DIR")):
        raw = Path(env_root) / "cmfgen" / "atomic"
    path = Path(raw or "~/Projects/carsus-data-cmfgen/atomic").expanduser()
    if (path / "atomic" / "HYD").is_dir():
        return path / "atomic"
    if (path / "HYD").is_dir():
        return path
    raise FileNotFoundError(f"CMFGEN atomic directory not found at {path}. Set ARAGORN_CMFGEN_DIR.")


def _label_parity(label: str) -> str | None:
    match = _PARITY_RE.search(cmf.strip_j(label))
    return None if match is None else match.group(1)


def _match_label(labels: np.ndarray, target: str) -> np.ndarray:
    """Return indices matching ``target`` exactly, falling back to J-stripped term labels."""
    exact = np.where(labels == target)[0]
    if exact.size > 0:
        return exact
    stripped = np.array([cmf.strip_j(str(label)) for label in labels])
    return np.where(stripped == target)[0]


def _stage_paths(
    root: Path, symbol: str, charge: int, version: str
) -> tuple[Path, Path, list[Path]]:
    if (symbol, charge) in _SPECIAL_PATHS:
        subdir, osc_name, col_name, phot_names = _SPECIAL_PATHS[(symbol, charge)]
        stage_dir = root / subdir
        return stage_dir / osc_name, stage_dir / col_name, [stage_dir / p for p in phot_names]
    if symbol not in _ELEMENTS:
        raise ValueError(f"Unsupported CMFGEN element {symbol!r}")
    stage_dir = root / _ELEMENTS[symbol][0] / _ROMAN[charge] / version
    if not stage_dir.is_dir():
        raise FileNotFoundError(f"CMFGEN stage directory not found: {stage_dir}")
    return stage_dir / "osc_data", stage_dir / "col_data", sorted(stage_dir.glob("phot_data_[A-Z]"))


def _sample_photoionization_block(
    block, threshold_ryd: float, nu_edge_hz: float, hyd_tables, n_points: int, t_max_k: float
) -> tuple[np.ndarray, np.ndarray]:
    k_t_hz = 1.380649e-16 * t_max_k / H_PLANCK
    x_max = max(1.0 + 40.0 * k_t_hz / nu_edge_hz, 4.0)
    x_grid = np.concatenate([[1.0], 1.0 + np.geomspace(1.0e-5, x_max - 1.0, n_points - 1)])
    sigma_mb = cmf.sigma_of_x(block, x_grid, threshold_ryd, hyd_tables)
    return x_grid * nu_edge_hz, np.maximum(sigma_mb, 0.0) * _MBARN_TO_CM2


def _read_cmfgen_stages(
    root: Path,
    symbol: str,
    stage_list: tuple[int, ...],
    version: str,
    max_levels_per_stage: int | dict[int, int] | None,
    include_top_ground: bool,
) -> list[dict]:
    """Read raw CMFGEN files for each requested ion stage plus optional top ground state."""
    raw_stages = []
    for charge in stage_list:
        osc_path, col_path, phot_paths = _stage_paths(root, symbol, charge, version)
        osc = cmf.read_osc(osc_path)
        col = cmf.read_collision_data(col_path) if col_path.is_file() else None
        phot = [cmf.read_phot(path) for path in phot_paths if path.is_file()]
        cap = (
            max_levels_per_stage.get(charge)
            if isinstance(max_levels_per_stage, dict)
            else max_levels_per_stage
        )
        n_keep = len(osc.labels) if cap is None else min(int(cap), len(osc.labels))
        raw_stages.append(
            {
                "charge": charge,
                "osc": osc,
                "col": col,
                "phot": phot,
                "n_keep": n_keep,
                "labels": osc.labels[:n_keep],
                "statistical_weight": osc.statistical_weight[:n_keep].astype(float),
                "energy_cm_inv": osc.energy_cm_inv[:n_keep].astype(float),
                "ion_energy_cm_inv": float(osc.ion_energy_cm_inv),
                "is_lumped_top": False,
            }
        )

    if include_top_ground:
        last_phot = raw_stages[-1]["phot"]
        g_top = float(last_phot[0].g_final) if last_phot else 1.0
        top_label = str(last_phot[0].final_state[0]) if last_phot else "ground"
        raw_stages.append(
            {
                "charge": stage_list[-1] + 1,
                "osc": None,
                "col": None,
                "phot": [],
                "n_keep": 1,
                "labels": np.array([top_label]),
                "statistical_weight": np.array([g_top]),
                "energy_cm_inv": np.array([0.0]),
                "ion_energy_cm_inv": np.nan,
                "is_lumped_top": True,
            }
        )
    return raw_stages


def _build_lines_and_two_photon(
    symbol: str, raw_stages: list[dict]
) -> tuple[el.LineList, el.TwoPhotonList | None, list[int]]:
    """Build bound-bound ``LineList`` and optional H/He ``TwoPhotonList``."""
    lower_indices, upper_indices, einstein_a, oscillator_f, wavelengths_ang = [], [], [], [], []
    lines_per_stage = []

    for stage in raw_stages:
        if stage["is_lumped_top"]:
            lines_per_stage.append(0)
            continue
        osc, n_keep, offset = stage["osc"], stage["n_keep"], stage["offset"]
        delta_e_cm = osc.energy_cm_inv[osc.upper_idx] - osc.energy_cm_inv[osc.lower_idx]
        valid = (
            (osc.lower_idx < n_keep)
            & (osc.upper_idx < n_keep)
            & (delta_e_cm > 0.0)
            & (osc.einstein_a > 0.0)
        )
        lower_indices.extend((osc.lower_idx[valid] + offset).tolist())
        upper_indices.extend((osc.upper_idx[valid] + offset).tolist())
        einstein_a.extend(osc.einstein_a[valid].tolist())
        oscillator_f.extend(osc.oscillator_strength[valid].tolist())
        wavelengths_ang.extend((1.0e8 / delta_e_cm[valid]).tolist())
        lines_per_stage.append(int(np.sum(valid)))

    lines = el.LineList(
        lower_idx=np.array(lower_indices, int),
        upper_idx=np.array(upper_indices, int),
        einstein_a_s1=np.array(einstein_a),
        oscillator_strength=np.array(oscillator_f),
        wavelength_angstrom=np.array(wavelengths_ang),
    )

    two_photon_lower, two_photon_upper, two_photon_rate = [], [], []
    for tp_symbol, tp_charge, low_label, up_label, rate_eff in _TWO_PHOTON:
        if tp_symbol != symbol:
            continue
        for stage in raw_stages:
            if stage["is_lumped_top"] or stage["charge"] != tp_charge:
                continue
            low_hits = _match_label(stage["labels"], low_label)
            up_hits = _match_label(stage["labels"], up_label)
            if low_hits.size > 0 and up_hits.size > 0:
                two_photon_lower.append(int(low_hits[0]) + stage["offset"])
                two_photon_upper.append(int(up_hits[0]) + stage["offset"])
                two_photon_rate.append(rate_eff)

    two_photon = (
        el.TwoPhotonList(
            lower_idx=np.array(two_photon_lower, int),
            upper_idx=np.array(two_photon_upper, int),
            einstein_a_s1=np.array(two_photon_rate),
        )
        if two_photon_lower
        else None
    )
    return lines, two_photon, lines_per_stage


def _build_photoionization(
    raw_stages: list[dict], hyd_tables, n_pi_points: int, pi_t_max_k: float
) -> tuple[el.PhotoionizationTable | None, list[tuple[int, int, float | None]]]:
    """Assemble multi-parent CMFGEN photoionization routes and per-stage coverage counts."""
    lower_indices, upper_indices, thresholds_ev, freq_rows, sigma_rows = [], [], [], [], []
    pi_coverage = []  # (n_tabulated, n_missing, lowest_missing_ev)

    for stage_idx, stage in enumerate(raw_stages):
        if stage["is_lumped_top"] or stage_idx == len(raw_stages) - 1:
            pi_coverage.append((0, 0, None))
            continue

        next_stage = raw_stages[stage_idx + 1]
        has_pi = np.zeros(len(stage["statistical_weight"]), dtype=bool)

        for phot in stage["phot"]:
            target_indices = np.empty(0, dtype=int)
            for candidate in phot.final_state:
                target_indices = _match_label(next_stage["labels"], candidate.strip())
                if target_indices.size > 0:
                    break
            if target_indices.size == 0:
                if next_stage["is_lumped_top"] or phot.final_exc_hz15 == 0.0:
                    ref_idx = 0
                else:
                    exc_cm_inv = phot.final_exc_hz15 * 1.0e15 / C_LIGHT
                    ref_idx = int(np.argmin(np.abs(next_stage["energy_cm_inv"] - exc_cm_inv)))
                ref_term = cmf.strip_j(str(next_stage["labels"][ref_idx]))
                target_indices = _match_label(next_stage["labels"], ref_term)

            g_target_sum = float(np.sum(next_stage["statistical_weight"][target_indices]))
            for block in phot.blocks:
                for level_idx in _match_label(stage["labels"], block.name):
                    has_pi[level_idx] = True
                    threshold_ryd = (
                        stage["ion_energy_cm_inv"] - stage["energy_cm_inv"][level_idx]
                    ) / _RYDBERG_CM_INV
                    if threshold_ryd <= 0.0:
                        continue
                    for target_idx in target_indices:
                        edge_cm_inv = (
                            stage["ion_energy_cm_inv"]
                            - stage["energy_cm_inv"][level_idx]
                            + next_stage["energy_cm_inv"][target_idx]
                        )
                        if edge_cm_inv <= 0.0:
                            continue
                        freq_hz, sigma_cm2 = _sample_photoionization_block(
                            block,
                            threshold_ryd,
                            edge_cm_inv * C_LIGHT,
                            hyd_tables,
                            n_pi_points,
                            pi_t_max_k,
                        )
                        branch_weight = (
                            float(next_stage["statistical_weight"][target_idx]) / g_target_sum
                        )
                        lower_indices.append(int(level_idx) + stage["offset"])
                        upper_indices.append(int(target_idx) + next_stage["offset"])
                        thresholds_ev.append(edge_cm_inv * _CM_INV_TO_EV)
                        freq_rows.append(freq_hz)
                        sigma_rows.append(sigma_cm2 * branch_weight)

        n_missing = int(np.sum(~has_pi))
        lowest_missing_ev = (
            float(np.min(stage["energy_cm_inv"][~has_pi]) * _CM_INV_TO_EV) if n_missing else None
        )
        pi_coverage.append((int(np.sum(has_pi)), n_missing, lowest_missing_ev))

    table = (
        el.PhotoionizationTable(
            lower_idx=np.array(lower_indices, int),
            upper_idx=np.array(upper_indices, int),
            threshold_ev=np.array(thresholds_ev),
            frequency_hz=np.vstack(freq_rows),
            sigma_cm2=np.vstack(sigma_rows),
            use_milne_rr=True,
        )
        if lower_indices
        else None
    )
    return table, pi_coverage


def _build_collisions_and_ci(
    raw_stages: list[dict],
    stage_names: list[str],
    lines_per_stage: list[int],
    pi_coverage: list[tuple[int, int, float | None]],
    fill_all_collision_pairs: bool,
) -> tuple[el.CollisionList | None, el.CollisionalIonizationTable | None, list[el.IonDataSummary]]:
    """Build tabulated + fallback bound-bound collisions, CMFGEN 'I' CI, and ion summaries."""
    temp_grids = [
        stage["col"].temperatures_k
        for stage in raw_stages
        if stage["col"] is not None and stage["col"].temperatures_k.size > 0
    ]
    common_temps_k = (
        np.unique(np.concatenate(temp_grids)) if temp_grids else np.array([1e3, 1e4, 1e5])
    )

    coll_lower, coll_upper, coll_upsilon = [], [], []
    fb_lower, fb_upper, fb_kind, fb_param = [], [], [], []
    ci_lower, ci_upper, ci_thresholds_ev, ci_omega_rows = [], [], [], []
    ion_summaries = []

    for stage_idx, stage in enumerate(raw_stages):
        stage_name = stage_names[stage_idx]
        if stage["is_lumped_top"]:
            ion_summaries.append(
                el.IonDataSummary(
                    stage_name, len(stage["statistical_weight"]), 0, notes=("lumped top ground",)
                )
            )
            continue

        col, osc = stage["col"], stage["osc"]
        offset, n_keep = stage["offset"], stage["n_keep"]
        next_stage = raw_stages[stage_idx + 1] if stage_idx < len(raw_stages) - 1 else None
        covered_pairs, accumulated_omega = set(), {}

        if col is not None and col.omega.shape[0] > 0:
            for low_name, up_name, omega_row in zip(
                col.lower_labels, col.upper_labels, col.omega, strict=True
            ):
                low_hits = _match_label(stage["labels"], str(low_name))
                if low_hits.size == 0:
                    low_hits = _match_label(stage["labels"], cmf.strip_j(str(low_name)))
                if low_hits.size == 0:
                    continue
                interp_omega = np.interp(common_temps_k, col.temperatures_k, omega_row)

                if str(up_name).strip() == "I":  # CMFGEN collisional ionization row
                    if next_stage is None:
                        continue
                    next_term = cmf.strip_j(str(next_stage["labels"][0]))
                    next_hits = _match_label(next_stage["labels"], next_term)
                    g_low_sum = float(np.sum(stage["statistical_weight"][low_hits]))
                    g_next_sum = float(np.sum(next_stage["statistical_weight"][next_hits]))
                    for level_idx in low_hits:
                        for target_idx in next_hits:
                            edge_ev = (
                                stage["ion_energy_cm_inv"]
                                - stage["energy_cm_inv"][level_idx]
                                + next_stage["energy_cm_inv"][target_idx]
                            ) * _CM_INV_TO_EV
                            if edge_ev <= 0.0:
                                continue
                            weight = float(
                                stage["statistical_weight"][level_idx]
                                * next_stage["statistical_weight"][target_idx]
                            ) / (g_low_sum * g_next_sum)
                            ci_lower.append(int(level_idx) + offset)
                            ci_upper.append(int(target_idx) + next_stage["offset"])
                            ci_thresholds_ev.append(float(edge_ev))
                            ci_omega_rows.append(interp_omega * weight)
                    continue

                up_hits = _match_label(stage["labels"], str(up_name))
                if up_hits.size == 0:
                    up_hits = _match_label(stage["labels"], cmf.strip_j(str(up_name)))
                if up_hits.size == 0:
                    continue
                g_low_sum = float(np.sum(stage["statistical_weight"][low_hits]))
                g_up_sum = float(np.sum(stage["statistical_weight"][up_hits]))
                split_weights = low_hits.size > 1 or up_hits.size > 1
                for idx_a in low_hits:
                    for idx_b in up_hits:
                        if idx_a == idx_b:
                            continue
                        if stage["energy_cm_inv"][idx_a] <= stage["energy_cm_inv"][idx_b]:
                            pair = (int(idx_a), int(idx_b))
                        else:
                            pair = (int(idx_b), int(idx_a))
                        weight = (
                            float(
                                stage["statistical_weight"][idx_a]
                                * stage["statistical_weight"][idx_b]
                            )
                            / (g_low_sum * g_up_sum)
                            if split_weights
                            else 1.0
                        )
                        if pair in accumulated_omega:
                            accumulated_omega[pair] = (
                                accumulated_omega[pair] + interp_omega * weight
                            )
                        else:
                            accumulated_omega[pair] = interp_omega * weight

            for (low_idx, up_idx), omega_vals in accumulated_omega.items():
                covered_pairs.add((low_idx, up_idx))
                coll_lower.append(low_idx + offset)
                coll_upper.append(up_idx + offset)
                coll_upsilon.append(omega_vals)

        n_tabulated = len(covered_pairs)
        n_van_regemorter = n_constant_omega = 0
        omega_scale = col.omega_scale if col is not None else 1.0
        omega_f0 = col.omega_f0 if col is not None else 0.1

        for low_raw, up_raw, f_value in zip(
            osc.lower_idx, osc.upper_idx, osc.oscillator_strength, strict=True
        ):
            low_idx, up_idx = int(low_raw), int(up_raw)
            if (
                low_idx >= n_keep
                or up_idx >= n_keep
                or low_idx == up_idx
                or stage["energy_cm_inv"][up_idx] <= stage["energy_cm_inv"][low_idx]
                or (low_idx, up_idx) in covered_pairs
            ):
                continue
            covered_pairs.add((low_idx, up_idx))
            parity_low = _label_parity(str(stage["labels"][low_idx]))
            parity_up = _label_parity(str(stage["labels"][up_idx]))
            is_e1 = f_value > 0.0 and (
                parity_low is None or parity_up is None or parity_low != parity_up
            )
            fb_lower.append(low_idx + offset)
            fb_upper.append(up_idx + offset)
            if is_e1:
                fb_kind.append(el.FALLBACK_VAN_REGEMORTER)
                fb_param.append(float(f_value) * omega_scale)
                n_van_regemorter += 1
            else:
                fb_kind.append(el.FALLBACK_CMFGEN_OMEGA_F0)
                fb_param.append(omega_f0)
                n_constant_omega += 1

        if fill_all_collision_pairs:
            for low_idx in range(n_keep):
                for up_idx in range(low_idx + 1, n_keep):
                    if (
                        stage["energy_cm_inv"][up_idx] > stage["energy_cm_inv"][low_idx]
                        and (low_idx, up_idx) not in covered_pairs
                    ):
                        covered_pairs.add((low_idx, up_idx))
                        fb_lower.append(low_idx + offset)
                        fb_upper.append(up_idx + offset)
                        fb_kind.append(el.FALLBACK_CMFGEN_OMEGA_F0)
                        fb_param.append(omega_f0)
                        n_constant_omega += 1

        n_pi_tab, n_pi_miss, lowest_missing_ev = pi_coverage[stage_idx]
        ion_summaries.append(
            el.IonDataSummary(
                stage_name=stage_name,
                n_levels=n_keep,
                n_lines=lines_per_stage[stage_idx],
                n_coll_tabulated=n_tabulated,
                n_coll_van_regemorter=n_van_regemorter,
                n_coll_constant_omega=n_constant_omega,
                n_pi_tabulated=n_pi_tab,
                n_pi_missing=n_pi_miss,
                lowest_missing_pi_ev=lowest_missing_ev,
                pi_source="CMFGEN phot_data (Milne RR)",
                recomb_source="Milne from PI",
                ci_source="CMFGEN col_data 'I'" if ci_lower else "none",
                notes=("no col_data; all collisions use fallbacks",) if col is None else (),
            )
        )

    collisions = (
        el.CollisionList(
            lower_idx=np.array(coll_lower, int),
            upper_idx=np.array(coll_upper, int),
            temperatures_k=common_temps_k,
            upsilon=(
                np.vstack(coll_upsilon) if coll_upsilon else np.zeros((0, len(common_temps_k)))
            ),
            fallback_lower_idx=np.array(fb_lower, int) if fb_lower else None,
            fallback_upper_idx=np.array(fb_upper, int) if fb_upper else None,
            fallback_kind=np.array(fb_kind, dtype=np.int32) if fb_kind else None,
            fallback_param=np.array(fb_param) if fb_param else None,
        )
        if (coll_lower or fb_lower)
        else None
    )
    collisional_ionization = (
        el.CollisionalIonizationTable(
            omega_lower_idx=np.array(ci_lower, int),
            omega_upper_idx=np.array(ci_upper, int),
            omega_threshold_ev=np.array(ci_thresholds_ev),
            omega_temperatures_k=common_temps_k,
            omega=np.vstack(ci_omega_rows),
        )
        if ci_lower
        else None
    )
    return collisions, collisional_ionization, ion_summaries


def load_cmfgen_element(
    symbol: str,
    stages: tuple[int, ...] | list[int],
    data_dir: str | Path | None = None,
    *,
    version: str = "19apr23",
    max_levels_per_stage: int | dict[int, int] | None = None,
    include_top_ground: bool = True,
    fill_all_collision_pairs: bool = False,
    n_pi_points: int = 200,
    pi_t_max_k: float = 5.0e4,
) -> el.Element:
    """Build a multi-ion :class:`Element` from CMFGEN atomic data files."""
    stage_list = tuple(int(s) for s in stages)
    if not stage_list or any(
        b != a + 1 for a, b in zip(stage_list[:-1], stage_list[1:], strict=True)
    ):
        raise ValueError(f"stages must be non-empty consecutive ascending ints, got {stage_list}")

    root = resolve_cmfgen_root(data_dir)
    hyd_dir = root / "HYD" / "I" / "5dec96"
    hyd_tables = cmf.read_hyd_tables(hyd_dir) if hyd_dir.is_dir() else None

    raw_stages = _read_cmfgen_stages(
        root, symbol, stage_list, version, max_levels_per_stage, include_top_ground
    )

    stage_names, stage_charges, stage_offsets = [], [], [0]
    state_names, stage_of_state, charge_of_state, ion_energy_ev = [], [], [], []
    for stage_idx, stage in enumerate(raw_stages):
        charge = stage["charge"]
        n_levels = len(stage["statistical_weight"])
        stage["offset"] = stage_offsets[-1]
        stage_name = f"{symbol} {_ROMAN[charge]}"
        stage_names.append(stage_name)
        stage_charges.append(charge)
        stage_offsets.append(stage["offset"] + n_levels)
        state_names.extend(f"{stage_name} {label}" for label in stage["labels"])
        stage_of_state.extend([stage_idx] * n_levels)
        charge_of_state.extend([charge] * n_levels)
        if stage_idx < len(raw_stages) - 1:
            ion_energy_ev.append(stage["ion_energy_cm_inv"] * _CM_INV_TO_EV)

    lines, two_photon, lines_per_stage = _build_lines_and_two_photon(symbol, raw_stages)
    photoionization, pi_coverage = _build_photoionization(
        raw_stages, hyd_tables, n_pi_points, pi_t_max_k
    )
    collisions, collisional_ionization, ion_summaries = _build_collisions_and_ci(
        raw_stages, stage_names, lines_per_stage, pi_coverage, fill_all_collision_pairs
    )

    _, atomic_number, atomic_mass_amu = _ELEMENTS[symbol]
    element = el.Element(
        symbol=symbol,
        atomic_number=atomic_number,
        atomic_mass_amu=atomic_mass_amu,
        stage_names=tuple(stage_names),
        stage_charges=tuple(stage_charges),
        stage_offsets=tuple(stage_offsets),
        state_names=tuple(state_names),
        stage_of_state=np.array(stage_of_state, dtype=np.int32),
        charge_of_state=np.array(charge_of_state, dtype=np.int32),
        energy_ev=np.concatenate([s["energy_cm_inv"] * _CM_INV_TO_EV for s in raw_stages]),
        ion_energy_ev=np.array(ion_energy_ev),
        statistical_weight=np.concatenate([s["statistical_weight"] for s in raw_stages]),
        lines=lines,
        collisions=collisions,
        photoionization=photoionization,
        collisional_ionization=collisional_ionization,
        two_photon=two_photon,
        summary=el.AtomicDataSummary(symbol, f"CMFGEN ({version})", tuple(ion_summaries)),
    )
    return jax.tree.map(jnp.asarray, element)
