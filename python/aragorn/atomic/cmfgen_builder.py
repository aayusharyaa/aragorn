"""Build `Element` class objects from CMFGEN atomic data files."""

from __future__ import annotations

import os
import re
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from aragorn.atomic import cmfgen_reader as cmf
from aragorn.atomic import element as el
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
    """Match ``target`` exactly, falling back to J-stripped term labels."""

    exact = np.where(labels == target)[0]
    if exact.size > 0:
        return exact
    return np.where(np.array([cmf.strip_j(str(lbl)) for lbl in labels]) == target)[0]


def _stage_paths(
    root: Path, symbol: str, charge: int, version: str
) -> tuple[Path, Path, list[Path]]:
    if (symbol, charge) in _SPECIAL_PATHS:
        subdir, osc_name, col_name, phot_names = _SPECIAL_PATHS[(symbol, charge)]
        d = root / subdir
        return d / osc_name, d / col_name, [d / p for p in phot_names]
    if symbol not in _ELEMENTS:
        raise ValueError(f"Unsupported CMFGEN element {symbol!r}")
    d = root / _ELEMENTS[symbol][0] / _ROMAN[charge] / version
    if not d.is_dir():
        raise FileNotFoundError(f"CMFGEN stage directory not found: {d}")
    return d / "osc_data", d / "col_data", sorted(d.glob("phot_data_[A-Z]"))


def _sample_pi(block, thr_ryd: float, nu_edge_hz: float, hyd, n_pts: int, t_max_k: float):
    k_t_hz = 1.380649e-16 * t_max_k / H_PLANCK
    x_max = max(1.0 + 40.0 * k_t_hz / nu_edge_hz, 4.0)
    x_grid = np.concatenate([[1.0], 1.0 + np.geomspace(1.0e-5, x_max - 1.0, n_pts - 1)])
    sigma_mb = cmf.sigma_of_x(block, x_grid, thr_ryd, hyd)
    return x_grid * nu_edge_hz, np.maximum(sigma_mb, 0.0) * _MBARN_TO_CM2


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
    """Build a multi-ion :class:`Element` from CMFGEN atomic data files.

    Parameters
    ----------
    symbol : `str`
        Element symbol (e.g. ``"H"``, ``"He"``, ``"O"``, ``"Fe"``, ``"Co"``).
    stages : `sequence` of `int`
        Strictly consecutive ascending ion charges (0 = neutral, e.g. ``(0, 1, 2)``).
    data_dir : `str`, `pathlib.Path`, or `None`, optional
        Path to CMFGEN ``atomic/`` directory; auto-resolved if omitted.
    version : `str`, optional
        CMFGEN dated subdirectory name for metal ions (default ``"19apr23"``).
    max_levels_per_stage : `int`, `dict`, or `None`, optional
        Optional cap on bound levels kept per stage (int or ``{charge: n_max}``).
    include_top_ground : `bool`, optional
        Append ``stages[-1] + 1`` as a single ground state so the top ion can ionize.
    fill_all_collision_pairs : `bool`, optional
        Assign CMFGEN's ``omega_f0`` fallback to all non-radiative pairs missing
        from ``col_data`` (default ``False`` keeps Fe-group tables compact).
    n_pi_points : `int`, optional
        Frequency points per photoionization route (default 200).
    pi_t_max_k : `float`, optional
        Upper temperature [K] used to size the photoionization energy grid.

    Returns
    -------
    element : `Element`
        Validated Equinox pytree with ``element.summary`` populated.
    """
    stage_list = tuple(int(s) for s in stages)
    if not stage_list or any(
        b != a + 1 for a, b in zip(stage_list[:-1], stage_list[1:], strict=True)
    ):
        raise ValueError(f"stages must be non-empty consecutive ascending ints, got {stage_list}")

    root = resolve_cmfgen_root(data_dir)
    hyd_dir = root / "HYD" / "I" / "5dec96"
    hyd = cmf.read_hyd_tables(hyd_dir) if hyd_dir.is_dir() else None

    # Read raw CMFGEN files per ion stage
    raw_stages = []
    for q in stage_list:
        osc_p, col_p, phot_ps = _stage_paths(root, symbol, q, version)
        osc = cmf.read_osc(osc_p)
        col = cmf.read_collision_data(col_p) if col_p.is_file() else None
        phot = [cmf.read_phot(p) for p in phot_ps if p.is_file()]
        cap = (
            max_levels_per_stage.get(q)
            if isinstance(max_levels_per_stage, dict)
            else max_levels_per_stage
        )
        n_keep = len(osc.labels) if cap is None else min(int(cap), len(osc.labels))
        raw_stages.append(
            {
                "charge": q,
                "osc": osc,
                "col": col,
                "phot": phot,
                "n_keep": n_keep,
                "labels": osc.labels[:n_keep],
                "g": osc.statistical_weight[:n_keep].astype(float),
                "energy_cm": osc.energy_cm_inv[:n_keep].astype(float),
                "ip_cm": float(osc.ion_energy_cm_inv),
                "lumped": False,
            }
        )

    if include_top_ground:
        last_phot = raw_stages[-1]["phot"]
        g_top = float(last_phot[0].g_final) if last_phot else 1.0
        lbl_top = str(last_phot[0].final_state[0]) if last_phot else "ground"
        raw_stages.append(
            {
                "charge": stage_list[-1] + 1,
                "osc": None,
                "col": None,
                "phot": [],
                "n_keep": 1,
                "labels": np.array([lbl_top]),
                "g": np.array([g_top]),
                "energy_cm": np.array([0.0]),
                "ip_cm": np.nan,
                "lumped": True,
            }
        )

    # Concatenate state manifold in ascending ion-stage order
    stage_names, stage_charges, stage_offsets = [], [], [0]
    state_names, stage_of_state, charge_of_state, ion_energy_ev = [], [], [], []
    for k, stg in enumerate(raw_stages):
        q, n_lvl = stg["charge"], len(stg["g"])
        stg["offset"] = stage_offsets[-1]
        name = f"{symbol} {_ROMAN[q]}"
        stage_names.append(name)
        stage_charges.append(q)
        stage_offsets.append(stg["offset"] + n_lvl)
        state_names.extend(f"{name} {lbl}" for lbl in stg["labels"])
        stage_of_state.extend([k] * n_lvl)
        charge_of_state.extend([q] * n_lvl)
        if k < len(raw_stages) - 1:
            ion_energy_ev.append(stg["ip_cm"] * _CM_INV_TO_EV)

    energy_ev = np.concatenate([s["energy_cm"] * _CM_INV_TO_EV for s in raw_stages])
    g_arr = np.concatenate([s["g"] for s in raw_stages])

    # Bound-bound radiative transitions
    line_lo, line_up, line_a, line_f, line_wl, lines_per_stage = [], [], [], [], [], []
    for stg in raw_stages:
        if stg["lumped"]:
            lines_per_stage.append(0)
            continue
        osc, n_keep, off = stg["osc"], stg["n_keep"], stg["offset"]
        de_cm = osc.energy_cm_inv[osc.upper_idx] - osc.energy_cm_inv[osc.lower_idx]
        ok = (
            (osc.lower_idx < n_keep)
            & (osc.upper_idx < n_keep)
            & (de_cm > 0.0)
            & (osc.einstein_a > 0.0)
        )
        line_lo.extend((osc.lower_idx[ok] + off).tolist())
        line_up.extend((osc.upper_idx[ok] + off).tolist())
        line_a.extend(osc.einstein_a[ok].tolist())
        line_f.extend(osc.oscillator_strength[ok].tolist())
        line_wl.extend((1.0e8 / de_cm[ok]).tolist())
        lines_per_stage.append(int(np.sum(ok)))

    lines = el.LineList(
        jnp.asarray(line_lo, dtype=jnp.int64),
        jnp.asarray(line_up, dtype=jnp.int64),
        jnp.asarray(line_a),
        jnp.asarray(line_f),
        jnp.asarray(line_wl),
    )

    # Two-photon decays (H I, He I, He II)
    tp_lo, tp_up, tp_a = [], [], []
    for sym, q, lo_lbl, up_lbl, a_eff in _TWO_PHOTON:
        if sym != symbol:
            continue
        for stg in raw_stages:
            if stg["lumped"] or stg["charge"] != q:
                continue
            lo_h, up_h = _match_label(stg["labels"], lo_lbl), _match_label(stg["labels"], up_lbl)
            if lo_h.size > 0 and up_h.size > 0:
                tp_lo.append(int(lo_h[0]) + stg["offset"])
                tp_up.append(int(up_h[0]) + stg["offset"])
                tp_a.append(a_eff)
    two_photon = (
        el.TwoPhotonList(jnp.asarray(tp_lo), jnp.asarray(tp_up), jnp.asarray(tp_a))
        if tp_lo
        else None
    )

    # Photoionization routes (multi-parent phot_data_A/B/...)
    pi_lo, pi_up, pi_thr, pi_freq, pi_sig = [], [], [], [], []
    pi_counts = []  # (n_tab, n_miss, lowest_miss_ev)
    for k, stg in enumerate(raw_stages):
        if stg["lumped"] or k == len(raw_stages) - 1:
            pi_counts.append((0, 0, None))
            continue
        nxt = raw_stages[k + 1]
        has_pi = np.zeros(len(stg["g"]), dtype=bool)
        for phot in stg["phot"]:
            targets = np.empty(0, dtype=int)
            for cand in phot.final_state:
                targets = _match_label(nxt["labels"], cand.strip())
                if targets.size > 0:
                    break
            if targets.size == 0:
                ref = (
                    0
                    if (nxt["lumped"] or phot.final_exc_hz15 == 0.0)
                    else int(
                        np.argmin(np.abs(nxt["energy_cm"] - phot.final_exc_hz15 * 1.0e15 / C_LIGHT))
                    )
                )
                targets = _match_label(nxt["labels"], cmf.strip_j(str(nxt["labels"][ref])))
            g_tgt_sum = float(np.sum(nxt["g"][targets]))

            for blk in phot.blocks:
                for lvl_i in _match_label(stg["labels"], blk.name):
                    has_pi[lvl_i] = True
                    thr_ryd = (stg["ip_cm"] - stg["energy_cm"][lvl_i]) / _RYDBERG_CM_INV
                    if thr_ryd <= 0.0:
                        continue
                    for tgt_k in targets:
                        edge_cm = stg["ip_cm"] - stg["energy_cm"][lvl_i] + nxt["energy_cm"][tgt_k]
                        if edge_cm <= 0.0:
                            continue
                        freq_hz, sig_cm2 = _sample_pi(
                            blk, thr_ryd, edge_cm * C_LIGHT, hyd, n_pi_points, pi_t_max_k
                        )
                        pi_lo.append(int(lvl_i) + stg["offset"])
                        pi_up.append(int(tgt_k) + nxt["offset"])
                        pi_thr.append(edge_cm * _CM_INV_TO_EV)
                        pi_freq.append(freq_hz)
                        pi_sig.append(sig_cm2 * float(nxt["g"][tgt_k]) / g_tgt_sum)

        n_miss = int(np.sum(~has_pi))
        low_ev = float(np.min(stg["energy_cm"][~has_pi]) * _CM_INV_TO_EV) if n_miss else None
        pi_counts.append((int(np.sum(has_pi)), n_miss, low_ev))

    photoionization = (
        el.PhotoionizationTable(
            jnp.asarray(pi_lo),
            jnp.asarray(pi_up),
            jnp.asarray(pi_thr),
            jnp.asarray(np.vstack(pi_freq)),
            jnp.asarray(np.vstack(pi_sig)),
            use_milne_rr=True,
        )
        if pi_lo
        else None
    )

    # Collisions (tabulated Upsilon + van Regemorter / Omega_f0) & CMFGEN 'I' CI
    t_grids = [
        s["col"].temperatures_k
        for s in raw_stages
        if s["col"] is not None and s["col"].temperatures_k.size
    ]
    common_temps = np.unique(np.concatenate(t_grids)) if t_grids else np.array([1e3, 1e4, 1e5])

    col_lo, col_up, col_ups = [], [], []
    fb_lo, fb_up, fb_kind, fb_param = [], [], [], []
    ci_lo, ci_up, ci_thr, ci_rows = [], [], [], []
    ion_summaries = []

    for k, stg in enumerate(raw_stages):
        name = stage_names[k]
        if stg["lumped"]:
            ion_summaries.append(
                el.IonDataSummary(name, len(stg["g"]), 0, notes=("lumped top ground",))
            )
            continue

        col, osc, off, n_keep = stg["col"], stg["osc"], stg["offset"], stg["n_keep"]
        nxt = raw_stages[k + 1] if k < len(raw_stages) - 1 else None
        covered, accum = set(), {}

        if col is not None and col.omega.shape[0] > 0:
            for lo_name, up_name, row in zip(
                col.lower_labels, col.upper_labels, col.omega, strict=True
            ):
                lo_h = _match_label(stg["labels"], str(lo_name))
                if lo_h.size == 0:
                    lo_h = _match_label(stg["labels"], cmf.strip_j(str(lo_name)))
                if lo_h.size == 0:
                    continue
                interp = np.interp(common_temps, col.temperatures_k, row)

                if str(up_name).strip() == "I":  # CMFGEN collisional ionization row
                    if nxt is None:
                        continue
                    nxt_h = _match_label(nxt["labels"], cmf.strip_j(str(nxt["labels"][0])))
                    g_lo_sum, g_nxt_sum = (
                        float(np.sum(stg["g"][lo_h])),
                        float(np.sum(nxt["g"][nxt_h])),
                    )
                    for i in lo_h:
                        for tgt in nxt_h:
                            edge_ev = (
                                stg["ip_cm"] - stg["energy_cm"][i] + nxt["energy_cm"][tgt]
                            ) * _CM_INV_TO_EV
                            if edge_ev > 0.0:
                                ci_lo.append(int(i) + off)
                                ci_up.append(int(tgt) + nxt["offset"])
                                ci_thr.append(float(edge_ev))
                                ci_rows.append(
                                    interp
                                    * float(stg["g"][i] * nxt["g"][tgt])
                                    / (g_lo_sum * g_nxt_sum)
                                )
                    continue

                up_h = _match_label(stg["labels"], str(up_name))
                if up_h.size == 0:
                    up_h = _match_label(stg["labels"], cmf.strip_j(str(up_name)))
                if up_h.size == 0:
                    continue
                g_lo_sum, g_up_sum = float(np.sum(stg["g"][lo_h])), float(np.sum(stg["g"][up_h]))
                split = lo_h.size > 1 or up_h.size > 1
                for a in lo_h:
                    for b in up_h:
                        if a == b:
                            continue
                        pair = (
                            (int(a), int(b))
                            if stg["energy_cm"][a] <= stg["energy_cm"][b]
                            else (int(b), int(a))
                        )
                        w = (
                            float(stg["g"][a] * stg["g"][b]) / (g_lo_sum * g_up_sum)
                            if split
                            else 1.0
                        )
                        accum[pair] = accum[pair] + interp * w if pair in accum else interp * w

            for (i, j), om in accum.items():
                covered.add((i, j))
                col_lo.append(i + off)
                col_up.append(j + off)
                col_ups.append(om)

        n_tab, n_vreg, n_const = len(covered), 0, 0
        omega_scale = col.omega_scale if col is not None else 1.0
        omega_f0 = col.omega_f0 if col is not None else 0.1

        for lo_i, up_i, f_val in zip(
            osc.lower_idx, osc.upper_idx, osc.oscillator_strength, strict=True
        ):
            i, j = int(lo_i), int(up_i)
            if (
                i >= n_keep
                or j >= n_keep
                or i == j
                or stg["energy_cm"][j] <= stg["energy_cm"][i]
                or (i, j) in covered
            ):
                continue
            covered.add((i, j))
            p_lo, p_up = _label_parity(str(stg["labels"][i])), _label_parity(str(stg["labels"][j]))
            is_e1 = f_val > 0.0 and (p_lo is None or p_up is None or p_lo != p_up)
            fb_lo.append(i + off)
            fb_up.append(j + off)
            if is_e1:
                fb_kind.append(el.FALLBACK_VAN_REGEMORTER)
                fb_param.append(float(f_val) * omega_scale)
                n_vreg += 1
            else:
                fb_kind.append(el.FALLBACK_CMFGEN_OMEGA_F0)
                fb_param.append(omega_f0)
                n_const += 1

        if fill_all_collision_pairs:
            for i in range(n_keep):
                for j in range(i + 1, n_keep):
                    if stg["energy_cm"][j] > stg["energy_cm"][i] and (i, j) not in covered:
                        covered.add((i, j))
                        fb_lo.append(i + off)
                        fb_up.append(j + off)
                        fb_kind.append(el.FALLBACK_CMFGEN_OMEGA_F0)
                        fb_param.append(omega_f0)
                        n_const += 1

        n_pi_tab, n_pi_miss, low_miss = pi_counts[k]
        ion_summaries.append(
            el.IonDataSummary(
                stage_name=name,
                n_levels=n_keep,
                n_lines=lines_per_stage[k],
                n_coll_tabulated=n_tab,
                n_coll_van_regemorter=n_vreg,
                n_coll_constant_omega=n_const,
                n_pi_tabulated=n_pi_tab,
                n_pi_missing=n_pi_miss,
                lowest_missing_pi_ev=low_miss,
                pi_source="CMFGEN phot_data (Milne RR)",
                recomb_source="Milne from PI",
                ci_source="CMFGEN col_data 'I'" if ci_lo else "none",
                notes=("no col_data; all collisions use fallbacks",) if col is None else (),
            )
        )

    collisions = (
        el.CollisionList(
            lower_idx=jnp.asarray(col_lo, dtype=jnp.int64),
            upper_idx=jnp.asarray(col_up, dtype=jnp.int64),
            temperatures_k=jnp.asarray(common_temps),
            upsilon=jnp.asarray(
                np.vstack(col_ups) if col_ups else np.zeros((0, len(common_temps)))
            ),
            fallback_lower_idx=jnp.asarray(fb_lo, dtype=jnp.int64),
            fallback_upper_idx=jnp.asarray(fb_up, dtype=jnp.int64),
            fallback_kind=jnp.asarray(fb_kind, dtype=jnp.int32),
            fallback_param=jnp.asarray(fb_param),
        )
        if (col_lo or fb_lo)
        else None
    )
    ci_table = (
        el.CollisionalIonizationTable.from_omega(
            ci_lo, ci_up, ci_thr, common_temps, np.vstack(ci_rows)
        )
        if ci_lo
        else None
    )

    _, atomic_num, atomic_mass = _ELEMENTS[symbol]
    return el.Element(
        symbol=symbol,
        atomic_number=atomic_num,
        atomic_mass_amu=atomic_mass,
        stage_names=tuple(stage_names),
        stage_charges=tuple(stage_charges),
        stage_offsets=tuple(stage_offsets),
        state_names=tuple(state_names),
        stage_of_state=jnp.asarray(stage_of_state, dtype=jnp.int32),
        charge_of_state=jnp.asarray(charge_of_state, dtype=jnp.int32),
        energy_ev=jnp.asarray(energy_ev),
        ion_energy_ev=jnp.asarray(ion_energy_ev),
        statistical_weight=jnp.asarray(g_arr),
        lines=lines,
        collisions=collisions,
        photoionization=photoionization,
        collisional_ionization=ci_table,
        two_photon=two_photon,
        summary=el.AtomicDataSummary(symbol, f"CMFGEN ({version})", tuple(ion_summaries)),
    )
