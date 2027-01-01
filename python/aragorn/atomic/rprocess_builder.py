"""Create `Element` objects out of the atomic data for r-process
elements using the Belfast atomic data loaded through `adas_reader.py`.

For each element/species the configurations/filepaths metadata
are in ``rprocess_species.toml``
"""

from __future__ import annotations

import os
import tomllib
from fractions import Fraction
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

from aragorn.atomic import adas_reader as adas
from aragorn.atomic import element as el
from aragorn.constants import C_LIGHT, EV_TO_ERG, H_PLANCK

_CM_INV_TO_EV = H_PLANCK * C_LIGHT / EV_TO_ERG
_RYDBERG_CM_INV = 109737.31568160
_RYDBERG_EV = 13.605693122994
_HZ_PER_EV = EV_TO_ERG / H_PLANCK
_MBARN_TO_CM2 = 1.0e-18
_L_LETTERS = "SPDFGHIK"
_ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII")

_SPECIES_TOML = Path(__file__).with_name("rprocess_species.toml")
_DEFAULT_KN_DIR = (
    Path.home()
    / "Library/CloudStorage/OneDrive-UniversityofCopenhagen/Projects/kilonovae/atomic_data"
)


def load_species_registry(toml_path: str | Path | None = None) -> dict[str, dict]:
    """Load species configurations from ``rprocess_species.toml`` (or custom path)."""
    path = Path(toml_path) if toml_path is not None else _SPECIES_TOML
    with path.open("rb") as fh:
        return tomllib.load(fh)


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


def _pad_rows(rows: list[np.ndarray]) -> np.ndarray:
    width = max(len(r) for r in rows)
    return np.stack([np.concatenate([r, np.full(width - len(r), r[-1])]) for r in rows])


def _active_parents(recomb: adas.ADASRecombinationData):
    """Return ``(active_ids, parent_energy_ev, parent_g)`` only for parents with rates."""
    active_ids = sorted(recomb.resolved.keys())
    if len(recomb.parents) == 0 or not active_ids:
        return [1], np.zeros(1), np.ones(1)
    by_idx = recomb.parents.set_index("idx")
    kept = [pid for pid in active_ids if pid in by_idx.index]
    if not kept:
        return [1], np.zeros(1), np.ones(1)
    e_ev = np.array([float(by_idx.loc[p, "energy_cm_inv"]) * _CM_INV_TO_EV for p in kept])
    g_val = np.array([float(by_idx.loc[p, "twoJ"]) + 1.0 for p in kept])
    return kept, e_ev, g_val


def _csv_recomb_table(temps_k, alpha, src_idx, tgt_idx, scale) -> el.RecombinationTable:
    return el.RecombinationTable(
        source_idx=jnp.asarray(src_idx, dtype=jnp.int64),
        target_idx=jnp.asarray(tgt_idx, dtype=jnp.int64),
        scale=jnp.asarray(scale),
        group_of_channel=jnp.zeros((len(src_idx),), dtype=jnp.int64),
        parent_energy_ev=jnp.zeros((1,)),
        parent_g=jnp.ones((1,)),
        log10_temperature_k=jnp.asarray(np.log10(temps_k)),
        table=jnp.asarray(alpha[None, None, :]),
        group_of_row=jnp.zeros((1,), dtype=jnp.int64),
        n_groups=1,
        log_interpolation=False,
        is_dielectronic=False,
    )


def _adas_total_table(recomb, src_idx, tgt_idx, *, is_dr: bool) -> el.RecombinationTable:
    active_ids, p_e, p_g = _active_parents(recomb)
    if recomb.totals is not None and all(
        f"parent_{p}" in recomb.totals.columns for p in active_ids
    ):
        temps = recomb.totals["T"].to_numpy(dtype=float)
        table = np.stack(
            [
                np.log10(np.maximum(recomb.totals[f"parent_{p}"].to_numpy(dtype=float), 1e-300))[
                    None, :
                ]
                for p in active_ids
            ]
        )
        group_of_row = np.zeros((1,), dtype=jnp.int64)
    else:
        temps = recomb.temperatures_k
        table = np.stack([np.log10(np.maximum(recomb.resolved[p], 1e-300)) for p in active_ids])
        group_of_row = np.zeros((table.shape[1],), dtype=jnp.int64)

    return el.RecombinationTable(
        source_idx=jnp.asarray(src_idx, dtype=jnp.int64),
        target_idx=jnp.asarray(tgt_idx, dtype=jnp.int64),
        scale=jnp.ones((len(src_idx),)),
        group_of_channel=jnp.zeros((len(src_idx),), dtype=jnp.int64),
        parent_energy_ev=jnp.asarray(p_e),
        parent_g=jnp.asarray(p_g),
        log10_temperature_k=jnp.asarray(np.log10(temps)),
        table=jnp.asarray(table),
        group_of_row=jnp.asarray(group_of_row, dtype=jnp.int64),
        n_groups=1,
        log_interpolation=True,
        is_dielectronic=is_dr,
    )


def _crossmatch_adas_levels(
    adf04_levels: pd.DataFrame,
    recomb_levels: pd.DataFrame,
    *,
    max_energy_cm_inv: float,
    max_diff_cm_inv: float = 8000.0,
) -> list[tuple[int, int]]:
    """Match bound ADAS levels (below IP) to ``adf04`` levels by ``(2J, parity, energy)``."""
    bound = recomb_levels[recomb_levels["energy_cm_inv"] < max_energy_cm_inv]
    used, matches = set(), []
    for adf_i, row in adf04_levels.iterrows():
        cands = bound[bound["twoJ"] == int(round(2.0 * float(row["J"])))]
        if row["parity"] is not None:
            p_cands = cands[cands["parity"] == row["parity"]]
            cands = p_cands if len(p_cands) > 0 else cands
        if len(cands) == 0:
            continue
        diffs = np.abs(cands["energy_cm_inv"].to_numpy(dtype=float) - float(row["energy_cm_inv"]))
        for pos in np.argsort(diffs):
            if diffs[pos] > max_diff_cm_inv:
                break
            rec_row = int(cands.iloc[pos]["idx"]) - 1
            if rec_row not in used:
                used.add(rec_row)
                matches.append((int(adf_i), rec_row))
                break
    return matches


def _adas_resolved_and_tail(
    recomb, matches, src_state: int, stage_off: int, tail_tgt: int, *, is_dr: bool
) -> tuple[el.RecombinationTable, el.RecombinationTail | None]:
    active_ids, p_e, p_g = _active_parents(recomb)
    temps = recomb.temperatures_k
    targets = [adf_i + stage_off for adf_i, _ in matches]
    rows = [rec_r for _, rec_r in matches]
    table = np.stack(
        [np.log10(np.maximum(recomb.resolved[p][rows, :], 1e-300)) for p in active_ids]
    )
    idx_arr = jnp.arange(len(targets), dtype=jnp.int64)

    resolved = el.RecombinationTable(
        source_idx=jnp.full((len(targets),), src_state, dtype=jnp.int64),
        target_idx=jnp.asarray(targets, dtype=jnp.int64),
        scale=jnp.ones((len(targets),)),
        group_of_channel=idx_arr,
        parent_energy_ev=jnp.asarray(p_e),
        parent_g=jnp.asarray(p_g),
        log10_temperature_k=jnp.asarray(np.log10(temps)),
        table=jnp.asarray(table),
        group_of_row=idx_arr,
        n_groups=len(targets),
        log_interpolation=True,
        is_dielectronic=is_dr,
    )
    if recomb.totals is None or not all(f"parent_{p}" in recomb.totals.columns for p in active_ids):
        return resolved, None

    tot_t = recomb.totals["T"].to_numpy(dtype=float)
    log_tot = np.stack(
        [
            np.log10(np.maximum(recomb.totals[f"parent_{p}"].to_numpy(dtype=float), 1e-300))
            for p in active_ids
        ]
    )
    tail = el.RecombinationTail(
        source_idx=jnp.asarray([src_state], dtype=jnp.int64),
        target_idx=jnp.asarray([tail_tgt], dtype=jnp.int64),
        parent_energy_ev=jnp.asarray(p_e),
        parent_g=jnp.asarray(p_g),
        log10_temperature_total=jnp.asarray(np.log10(tot_t)),
        log10_alpha_total=jnp.asarray(log_tot),
        log10_temperature_res=jnp.asarray(np.log10(temps)),
        log10_alpha_resolved=jnp.asarray(table),
    )
    return resolved, tail


def _load_levels(root: Path, cfg: dict, n_levels: int | None):
    """Read ``adf04`` levels plus optional NIST energy and Einstein-A overrides."""
    
    adf04 = adas.read_adf04(root / cfg["adf04"])
    cap = cfg.get("default_n_levels") if n_levels is None else n_levels
    lvls = (adf04.levels.iloc[:cap] if cap is not None else adf04.levels).reset_index(drop=True)
    g_arr = lvls["g"].to_numpy(dtype=float)
    keys = [(str(c), float(j)) for c, j in zip(lvls["config"], lvls["J"], strict=True)]

    if cfg.get("nist_levels"):
        nl = adas.read_nist_levels_tsv(root / cfg["nist_levels"])
        nist_e = {
            (str(c), float(j)): float(e)
            for c, j, e in zip(nl["config"], nl["J"], nl["energy_cm_inv"], strict=True)
        }
        e_cm = np.array([nist_e[k] for k in keys])
    else:
        e_cm = lvls["energy_cm_inv"].to_numpy(dtype=float)

    nist_a = None
    if cfg.get("nist_lines"):
        nln = adas.read_nist_lines_csv(root / cfg["nist_lines"])
        nist_a = {
            ((str(lc), float(lj)), (str(uc), float(uj))): float(a)
            for lc, lj, uc, uj, a in zip(
                nln["lower_config"],
                nln["lower_J"],
                nln["upper_config"],
                nln["upper_J"],
                nln["einstein_a"],
                strict=True,
            )
        }
    return adf04, lvls, e_cm, g_arr, keys, nist_a


def _build_stage_layout(symbol: str, cfg: dict, lvls: pd.DataFrame, e_cm: np.ndarray, g_arr):
    """Concatenate ascending ion stages around the resolved ``adf04`` stage."""
    
    ips = tuple(cfg["ion_energies_ev"])
    n_stages = len(ips) + 1
    res_stage = cfg.get("resolved_stage", 1)
    stage_names = tuple(f"{symbol} {_ROMAN[q]}" for q in range(n_stages))
    stage_lbl = stage_names[res_stage]
    e_ev = e_cm * _CM_INV_TO_EV

    if cfg.get("nist_levels"):
        res_names = [
            f"{stage_lbl} {c} {int(m)}{_L_LETTERS[int(lv)]}{'*' if int(lv) % 2 else ''} "
            f"{Fraction(float(j)).limit_denominator()}"
            for c, m, lv, j in zip(
                lvls["config"], lvls["spin_mult"], lvls["L"], lvls["J"], strict=True
            )
        ]
    else:
        res_names = [f"{stage_lbl} {r['config']} J={r['J']}" for _, r in lvls.iterrows()]

    offsets, state_names, stage_of_state, e_parts, g_parts = [0], [], [], [], []
    for k in range(n_stages):
        if k == res_stage:
            state_names.extend(res_names)
            stage_of_state.extend([k] * len(g_arr))
            e_parts.append(e_ev)
            g_parts.append(g_arr)
            offsets.append(offsets[-1] + len(g_arr))
        else:
            state_names.append(f"{stage_names[k]} ground")
            stage_of_state.append(k)
            e_parts.append(np.array([0.0]))
            g_parts.append(np.array([1.0]))
            offsets.append(offsets[-1] + 1)

    return {
        "ips": ips,
        "n_stages": n_stages,
        "res_stage": res_stage,
        "stage_names": stage_names,
        "offsets": offsets,
        "state_names": tuple(state_names),
        "stage_of_state": stage_of_state,
        "energy_ev": np.concatenate(e_parts),
        "g_arr": np.concatenate(g_parts),
        "stage_states": [list(range(offsets[k], offsets[k + 1])) for k in range(n_stages)],
    }


def _build_lines_and_collisions(
    adf04: adas.ADF04Data,
    lvls: pd.DataFrame,
    e_cm: np.ndarray,
    g_arr: np.ndarray,
    keys: list,
    nist_a: dict | None,
    *,
    offset: int,
    deduplicate: bool,
    a_values: str,
    include_forbidden: bool,
) -> tuple[el.LineList, el.CollisionList]:
    """Build bound-bound ``LineList`` and tabulated ``CollisionList`` from ``adf04``."""
    
    n_lvl = len(lvls)
    parities = lvls["L"].to_numpy(dtype=int) % 2
    j_vals = lvls["J"].to_numpy(dtype=float)

    if deduplicate:
        pair_ups, pair_a = {}, {}
        for i in range(len(adf04.upper_idx)):
            lo, up = int(adf04.lower_idx[i]), int(adf04.upper_idx[i])
            if lo < n_lvl and up < n_lvl:
                pair_ups[(lo, up)] = adf04.upsilon[i]
                if adf04.einstein_a[i] > 0.0:
                    pair_a[(lo, up)] = float(adf04.einstein_a[i])
        trans = [((lo, up), pair_a.get((lo, up), 0.0), ups) for (lo, up), ups in pair_ups.items()]
    else:
        trans = [
            (
                (int(adf04.lower_idx[i]), int(adf04.upper_idx[i])),
                float(adf04.einstein_a[i]),
                adf04.upsilon[i],
            )
            for i in range(len(adf04.upper_idx))
            if int(adf04.lower_idx[i]) < n_lvl and int(adf04.upper_idx[i]) < n_lvl
        ]

    line_lo, line_up, line_a, line_f, line_wl = [], [], [], [], []
    col_lo, col_up, col_ups = [], [], []
    for (lo, up), a_m24, ups in trans:
        col_lo.append(lo + offset)
        col_up.append(up + offset)
        col_ups.append(ups)
        de_cm = e_cm[up] - e_cm[lo]
        if de_cm <= 0.0:
            continue
        a_nist = nist_a.get((keys[lo], keys[up])) if nist_a else None
        if a_values == "nist-override":
            a_use = a_nist if a_nist is not None else a_m24
        elif a_values == "m24":
            a_use = a_m24
        elif a_values == "nist-only":
            a_use = a_nist or 0.0
        else:
            raise ValueError(f"Unknown a_values mode: {a_values!r}")
        is_e1 = (parities[up] != parities[lo]) and (abs(j_vals[up] - j_vals[lo]) <= 1.0)
        if a_use > 0.0 and (include_forbidden or is_e1):
            wl_ang = 1.0e8 / de_cm
            line_lo.append(lo + offset)
            line_up.append(up + offset)
            line_a.append(a_use)
            line_f.append(1.4991938e-16 * (g_arr[up] / g_arr[lo]) * (wl_ang**2) * a_use)
            line_wl.append(wl_ang)

    lines = el.LineList(
        jnp.asarray(line_lo, dtype=jnp.int64),
        jnp.asarray(line_up, dtype=jnp.int64),
        jnp.asarray(line_a),
        jnp.asarray(line_f),
        jnp.asarray(line_wl),
    )
    collisions = el.CollisionList.from_tabulated(
        col_lo, col_up, adf04.temperatures_k, np.vstack(col_ups)
    )
    return lines, collisions


def _match_rmatrix_pi(
    lvls: pd.DataFrame,
    e_cm: np.ndarray,
    ip_cm: float,
    blocks: list[adas.PhotoionizationBlock],
    *,
    bridge: pd.DataFrame | None,
    threshold_mode: str,
    n_points: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Map Belfast R-matrix PI blocks onto ``adf04`` levels (bridged or direct)."""
    
    matched, used = {}, set()
    by_idx = bridge.set_index("idx") if bridge is not None else None

    for blk in blocks:
        if by_idx is not None:
            if blk.index not in by_idx.index:
                continue
            b = by_idx.loc[blk.index]
            cands = lvls[np.isclose(lvls["J"].to_numpy(dtype=float), float(b["twoJ"]) / 2.0)]
            p_cands = cands[cands["parity"] == int(b["parity"])]
            cands = p_cands if len(p_cands) > 0 else cands
            if len(cands) == 0:
                continue
            diffs = np.abs(cands["energy_cm_inv"].to_numpy(dtype=float) - float(b["energy_cm_inv"]))
            chosen = next(
                (
                    int(cands.index[p])
                    for p in np.argsort(diffs)
                    if diffs[p] <= 2000.0 and int(cands.index[p]) not in used
                ),
                None,
            )
            if chosen is None:
                continue
            e_ryd = blk.energy_ryd.copy()
        else:
            cands = lvls[(lvls["L"] == blk.orbital_l) & (lvls["J"] == blk.j_value)]
            if len(cands) == 0:
                continue
            idx = cands.index.to_numpy()
            nist_ryd = (ip_cm - e_cm[idx]) / _RYDBERG_CM_INV
            best = int(np.argmin(np.abs(nist_ryd - blk.threshold_ryd)))
            if abs(nist_ryd[best] - blk.threshold_ryd) > 3.0e-3:
                continue
            chosen = int(idx[best])
            e_ryd = blk.energy_ryd.copy()
            if threshold_mode == "shift":
                e_ryd -= e_ryd[0] - nist_ryd[best]
            elif threshold_mode == "rescale":
                e_ryd *= 8.107e-1 / 8.608e-1
            elif threshold_mode != "none":
                raise ValueError(f"Unknown pi_threshold_mode: {threshold_mode!r}")

        used.add(chosen)
        matched[chosen] = el.rebin_photoionization(
            e_ryd * _RYDBERG_EV * _HZ_PER_EV, blk.sigma_mb * _MBARN_TO_CM2, n_points=n_points
        )
    return matched


def _build_photoionization(
    root: Path,
    cfg: dict,
    lvls: pd.DataFrame,
    e_cm: np.ndarray,
    ip_ev: float,
    *,
    res_stage: int,
    offset: int,
    nxt_idx: int | None,
    mode: str,
    threshold_mode: str,
    n_points: int,
) -> tuple[el.PhotoionizationTable | None, tuple[int, int, int, float | None]]:
    """Build Belfast R-matrix + optional Kramers hydrogenic photoionization table."""
    
    e_ev = e_cm * _CM_INV_TO_EV
    thr_ev = ip_ev - e_ev
    matched_pi = {}
    if "tabulated" in mode and cfg.get("pi_file"):
        blocks = adas.read_photoion_cross_sections(root / cfg["pi_file"])
        if cfg.get("pi_max_blocks") is not None:
            blocks = blocks[: cfg["pi_max_blocks"]]
        bridge = adas.read_ener_bridge(root / cfg["pi_bridge"]) if cfg.get("pi_bridge") else None
        matched_pi = _match_rmatrix_pi(
            lvls,
            e_cm,
            ip_ev / _CM_INV_TO_EV,
            blocks,
            bridge=bridge,
            threshold_mode=threshold_mode,
            n_points=n_points,
        )

    pi_lo, pi_thr, pi_f, pi_s = [], [], [], []
    n_tab = n_hyd = n_miss = 0
    low_miss = None
    for i in range(len(lvls)):
        if i in matched_pi and mode in ("tabulated", "tabulated+hydrogenic"):
            freq, sig = matched_pi[i]
            n_tab += 1
        elif mode in ("tabulated+hydrogenic", "hydrogenic"):
            freq, sig = el.hydrogenic_photoionization(
                float(thr_ev[i]), float(res_stage + 1), n_points=min(n_points, 200)
            )
            n_hyd += 1
        else:
            n_miss += 1
            low_miss = float(e_ev[i]) if low_miss is None else low_miss
            continue
        pi_lo.append(i + offset)
        pi_thr.append(float(thr_ev[i]))
        pi_f.append(freq)
        pi_s.append(sig)

    table = (
        el.PhotoionizationTable(
            jnp.asarray(pi_lo, dtype=jnp.int64),
            jnp.full((len(pi_lo),), nxt_idx, dtype=jnp.int64),
            jnp.asarray(pi_thr),
            jnp.asarray(_pad_rows(pi_f)),
            jnp.asarray(_pad_rows(pi_s)),
            use_milne_rr=False,
        )
        if pi_lo and nxt_idx is not None
        else None
    )
    return table, (n_tab, n_hyd, n_miss, low_miss)


def _build_collisional_ionization(
    root: Path,
    cfg: dict,
    lvls: pd.DataFrame,
    thr_ev: np.ndarray,
    *,
    offset: int,
    nxt_idx: int | None,
    mode: str,
) -> el.CollisionalIonizationTable | None:
    """Build Ballance DW-CA ``caxout`` + Lotz (1968) collisional ionization table."""
    
    if mode == "none" or nxt_idx is None:
        return None
    ci_dir = (root / cfg["ci_dir"]) if cfg.get("ci_dir") else None
    ci_lo, ci_e, ci_s = [], [], []
    for i in range(len(lvls)):
        cax = (ci_dir / f"caxout.{lvls.loc[i, 'config']}") if ci_dir else None
        if mode == "legacy":
            if cax is None or not cax.is_file():
                continue
            ee, ss = adas.read_ballance_caxout(cax, 10.93, start_at_threshold=False)
        elif mode == "tabulated+lotz" and cax is not None and cax.is_file():
            ee, ss = adas.read_ballance_caxout(cax, float(thr_ev[i]), start_at_threshold=True)
        elif mode in ("tabulated+lotz", "lotz"):
            ee, ss = el.lotz_collisional_ionization(float(thr_ev[i]))
        else:
            raise ValueError(f"Unknown collisional_ionization mode: {mode!r}")
        ci_lo.append(i + offset)
        ci_e.append(ee)
        ci_s.append(ss)
    return (
        el.CollisionalIonizationTable.from_sigma(
            ci_lo, [nxt_idx] * len(ci_lo), _pad_rows(ci_e), _pad_rows(ci_s)
        )
        if ci_lo
        else None
    )


def _build_recombination(
    root: Path,
    cfg: dict,
    lvls: pd.DataFrame,
    g_arr: np.ndarray,
    ip_cm: float,
    layout: dict,
    *,
    mode: str | None,
    tail_target: str,
) -> tuple[tuple[el.RecombinationTable, ...], tuple[el.RecombinationTail, ...], list[str], str]:
    """Build CSV and ADAS ``adf09``/``adf48`` recombination tables and high-n tails."""
    
    offsets, stage_states = layout["offsets"], layout["stage_states"]
    res_stage = layout["res_stage"]
    off = offsets[res_stage]
    nxt_idx = offsets[res_stage + 1] if res_stage + 1 < layout["n_stages"] else None

    tables, tails, notes = [], [], []
    for kind, src_k, tgt_k, rel_path, extra in cfg.get("recomb_other", ()):
        src_s = stage_states[src_k]
        tgt_s = [offsets[tgt_k]] * len(src_s)
        if kind == "csv":
            t_k, a_k = adas.read_recombination_csv(root / rel_path, rate_column=extra)
            tables.append(_csv_recomb_table(t_k, a_k, src_s, tgt_s, np.ones(len(src_s))))
        else:
            parsed = adas.read_adas_recomb(root / rel_path)
            if len(parsed.resolved) < parsed.n_initial_parents:
                notes.append(
                    f"{Path(rel_path).name} truncated "
                    f"({len(parsed.resolved)}/{parsed.n_initial_parents} parents)"
                )
            tables.append(_adas_total_table(parsed, src_s, tgt_s, is_dr=extra))

    rec_mode = mode or cfg.get("default_recomb_mode", "none")
    if nxt_idx is not None and rec_mode != "none":
        if rec_mode in ("total_g", "ground"):
            rel_path, col_idx = cfg["recomb_resolved_csv"]
            t_r, a_r = adas.read_recombination_csv(root / rel_path, rate_column=col_idx)
            tgts = stage_states[res_stage] if rec_mode == "total_g" else [off]
            w = (g_arr / np.sum(g_arr)) if rec_mode == "total_g" else np.ones(1)
            tables.append(_csv_recomb_table(t_r, a_r, [nxt_idx] * len(tgts), tgts, w))
        elif rec_mode == "adas_resolved":
            tail_idx = off if tail_target == "ground" else (off + len(lvls) - 1)
            for rel_path, is_dr in cfg.get("recomb_resolved_adas", ()):
                parsed = adas.read_adas_recomb(root / rel_path)
                matches = _crossmatch_adas_levels(lvls, parsed.levels, max_energy_cm_inv=ip_cm)
                tbl, tail = _adas_resolved_and_tail(
                    parsed, matches, nxt_idx, off, tail_idx, is_dr=is_dr
                )
                tables.append(tbl)
                if tail is not None:
                    tails.append(tail)
        else:
            raise ValueError(f"Unknown recombination_mode: {rec_mode!r}")

    return tuple(tables), tuple(tails), notes, rec_mode


def _build_nonthermal(cfg: dict, layout: dict) -> el.NonThermalTable | None:
    work = cfg.get("work_per_ion_ev")
    if not work:
        return None
    nt_lo, nt_up, nt_w = [], [], []
    for k in range(layout["n_stages"] - 1):
        states_k = layout["stage_states"][k]
        nt_lo.extend(states_k)
        nt_up.extend([layout["offsets"][k + 1]] * len(states_k))
        nt_w.extend([work[k]] * len(states_k))
    return el.NonThermalTable(jnp.asarray(nt_lo), jnp.asarray(nt_up), jnp.asarray(nt_w))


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
    """Build a multi-ion r-process :class:`Element` from ``rprocess_species.toml``.

    Parameters
    ----------
    symbol : `str`
        Element symbol present in ``rprocess_species.toml`` (e.g. ``"Sr"``, ``"Y"``).
    data_dir : `str`, `pathlib.Path`, or `None`, optional
        Path to ``kilonovae/atomic_data``; auto-resolved if omitted.
    n_levels : `int` or `None`, optional
        Optional cap on resolved ``adf04`` levels (defaults to species TOML).
    a_values : ``{"nist-override", "m24", "nist-only"}``, optional
        Source of radiative A-values when a NIST line table is configured.
    photoionization : ``{"tabulated+hydrogenic", "tabulated", "hydrogenic", "none"}``
        Photoionization source; defaults to R-matrix blocks + Kramers fill.
    pi_threshold_mode : ``{"shift", "rescale", "none"}``, optional
        Threshold alignment for unbridged R-matrix blocks (default ``"shift"``).
    n_pi_points : `int`, optional
        Target frequency nodes per PI route after rebinning (default 500).
    collisional_ionization : ``{"tabulated+lotz", "lotz", "legacy", "none"}``
        Collisional ionization source (Ballance ``caxout`` + Lotz 1968 default).
    recombination_mode : ``{"total_g", "ground", "adas_resolved", "none"}`` or `None`
        How the ion above the resolved stage recombines into resolved levels.
    tail_target : ``{"ground", "highest"}``, optional
        Target level receiving the ADAS high-n cascade tail.
    include_forbidden : `bool`, optional
        If ``False``, drop parity-conserving / non-E1 transitions.
    species_toml : `str`, `pathlib.Path`, or `None`, optional
        Optional custom TOML registry path replacing the bundled one.
    species_config : `dict` or `None`, optional
        Optional inline species config dict overriding the TOML entry.
    """

    cfg = (
        species_config
        if species_config is not None
        else load_species_registry(species_toml)[symbol]
    )
    root = resolve_rprocess_data_dir(data_dir)

    adf04, lvls, e_cm, g_arr, keys, nist_a = _load_levels(root, cfg, n_levels)
    layout = _build_stage_layout(symbol, cfg, lvls, e_cm, g_arr)
    res_stage = layout["res_stage"]
    off = layout["offsets"][res_stage]
    nxt_idx = layout["offsets"][res_stage + 1] if res_stage + 1 < layout["n_stages"] else None
    ip_ev = layout["ips"][res_stage]

    lines, collisions = _build_lines_and_collisions(
        adf04, lvls, e_cm, g_arr, keys, nist_a, offset=off, deduplicate=bool(cfg.get("deduplicate", False)),
        a_values=a_values, include_forbidden=include_forbidden,
    )
    pi_table, (n_pi_tab, n_pi_hyd, n_pi_miss, low_miss) = _build_photoionization(
        root, cfg, lvls, e_cm, ip_ev, res_stage=res_stage,
        offset=off, nxt_idx=nxt_idx, mode=photoionization, threshold_mode=pi_threshold_mode, n_points=n_pi_points,
    )
    ci_table = _build_collisional_ionization(
        root, cfg, lvls, ip_ev - e_cm * _CM_INV_TO_EV, offset=off,
        nxt_idx=nxt_idx, mode=collisional_ionization,
    )
    rec_tables, rec_tails, notes, rec_mode = _build_recombination(root, cfg, lvls, g_arr, ip_ev / _CM_INV_TO_EV,
                                                layout, mode=recombination_mode,tail_target=tail_target)
    nonthermal = _build_nonthermal(cfg, layout)

    ions = [
        el.IonDataSummary(
            stage_name=name,
            n_levels=len(lvls),
            n_lines=lines.n_lines,
            n_coll_tabulated=int(collisions.lower_idx.shape[0]),
            n_pi_tabulated=n_pi_tab,
            n_pi_hydrogenic=n_pi_hyd,
            n_pi_missing=n_pi_miss,
            lowest_missing_pi_ev=low_miss,
            pi_source=photoionization,
            recomb_source=rec_mode,
            ci_source=collisional_ionization,
            notes=tuple(notes),
        )
        if k == res_stage
        else el.IonDataSummary(stage_name=name, n_levels=1, n_lines=0, notes=("lumped ground",))
        for k, name in enumerate(layout["stage_names"])
    ]

    stage_arr = jnp.asarray(layout["stage_of_state"], dtype=jnp.int32)
    return el.Element(
        symbol=symbol,
        atomic_number=cfg["atomic_number"],
        atomic_mass_amu=cfg["atomic_mass_amu"],
        stage_names=layout["stage_names"],
        stage_charges=tuple(range(layout["n_stages"])),
        stage_offsets=tuple(layout["offsets"]),
        state_names=layout["state_names"],
        stage_of_state=stage_arr,
        charge_of_state=stage_arr,
        energy_ev=jnp.asarray(layout["energy_ev"]),
        ion_energy_ev=jnp.asarray(layout["ips"]),
        statistical_weight=jnp.asarray(layout["g_arr"]),
        lines=lines,
        collisions=collisions,
        photoionization=pi_table,
        recombination_tables=rec_tables,
        recombination_tails=rec_tails,
        collisional_ionization=ci_table,
        nonthermal=nonthermal,
        summary=el.AtomicDataSummary(symbol, cfg.get("dataset_label", cfg["adf04"]), tuple(ions)),
    )