"""The statistics of the paper, from the measures of the cells (samples.context).

Unit of analysis: the cell type (median over its measured cells, right optic lobe of FAFB) unless stated. Size
control: partial Spearman correlation given log cable length and log synapse count; "beyond size": the rank residual
after the same regression. Intervals: 95% bootstrap over types.
"""

import collections
import itertools
import math
import os
import re

import numpy as np
from scipy.stats import rankdata, spearmanr

from c18n import model, skeletons
from c18n.data import CACHE, FAFB_DATASET, layer_names, type_names
from c18n.literature import LABELS, SEUNG_CANDIDATES, SEUNG_POOL
from c18n.measures import (
    COMPARTMENT_RM_FACTORS,
    COMPARTMENT_THRESHOLD,
    FOOTPRINT_RM_FACTOR,
    FREQUENCIES_HZ,
    MAX_PAIR_SYNAPSES,
    MIXING_LEVEL,
    MIXING_LEVELS,
    RM_FACTORS,
    ROBUST_RM_FACTORS,
    SKELETON,
    SYNAPSE_LOADS_PS,
    TreeDistances,
    flow_segregation,
    min_cuts,
    mixing_index,
    mixing_length,
    sampled_pairs,
    whole_skeleton_electrics,
)
from c18n.samples import (
    CONTROL_TYPES,
    EXAMPLES,
    by_type,
    compartments,
    robustness,
    seung_cells,
    unrepaired,
)

# Wide-field: at most this many cells of the type in one optic lobe (about 800 columns per eye).
WIDE_FIELD_CELLS = 50
# Literature labels among larger cells: at most this many cells per lobe (at 50 or 100 almost no pooling label is left).
LABEL_WIDE_CELLS = 200
# Intermingled by the segregation index (its floor; about 0 when inputs and outputs are mixed).
SEGREGATION_FLOOR = 0.02
# Effectively one-output: multi-output share below this.
ONE_OUTPUT = 0.05
# "Clearly above its null": loss beyond the null larger than this.
EXCESS = 0.05
# Compartmentalized cells of the whole-brain sample.
HIGH_COMP = 0.5
BOOTSTRAP = 2000
PERMUTATIONS = 20000
# Literature units counted once in the validation: subtypes labeled from one source that does not split them.
_UNITS = {
    "T4": ("T4a", "T4b", "T4c", "T4d"),
    "T5": ("T5a", "T5b", "T5c", "T5d"),
    "Dm3": ("Dm3p", "Dm3q", "Dm3v"),
}


def _rho(x, y):
    return float(spearmanr(np.asarray(x, float), np.asarray(y, float))[0])


def _size(t):
    return [np.log(t["cable_um"]), np.log(t["n_in"] + t["n_out"])]


def _residual(v, controls):
    # Ranks of v after regressing out the ranks of the controls.
    z = np.column_stack([np.ones(len(v))] + [rankdata(c) for c in controls])
    r = rankdata(v)
    return r - z @ np.linalg.lstsq(z, r, rcond=None)[0]


def partial(x, y, controls):
    """Spearman partial correlation: correlation of the rank residuals after regressing out the control ranks."""
    return float(
        np.corrcoef(
            _residual(np.asarray(x, float), controls),
            _residual(np.asarray(y, float), controls),
        )[0, 1]
    )


def beyond_size(t, key):
    # A measure beyond size, per type: rank residual given log cable length and log synapse count.
    return _residual(np.asarray(t[key], float), _size(t))


def _bootstrap(stat, n, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(
        [stat(rng.integers(0, n, n)) for _ in range(BOOTSTRAP)], [2.5, 97.5]
    )


def rho_ci(t, x, y, mask=None, given_size=True, controls=None):
    """Spearman ρ (and the partial ρ given size, or given the controls) with bootstrap CIs, over the types in mask."""
    idx = np.flatnonzero(np.ones(len(t["type"]), bool) if mask is None else mask)
    xs, ys = np.asarray(t[x], float)[idx], np.asarray(t[y], float)[idx]
    size = [s[idx] for s in (_size(t) if controls is None else controls)]
    out = {
        "n": len(idx),
        "rho": _rho(xs, ys),
        "rho_ci": _bootstrap(lambda i: _rho(xs[i], ys[i]), len(idx)),
    }
    if given_size:
        out["partial"] = partial(xs, ys, size)
        out["partial_ci"] = _bootstrap(
            lambda i: partial(xs[i], ys[i], [s[i] for s in size]), len(idx)
        )
    return out


def auc(scores, positive, negative):
    """Probability that a positive scores above a negative (ties count half), with a two-sided permutation p."""
    scores = np.asarray(scores, float)
    a, b = scores[positive], scores[negative]

    def value(x, y):
        return float(
            ((x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])).mean()
        )

    observed = value(a, b)
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(0)
    more = 0
    for _ in range(PERMUTATIONS):
        p = rng.permutation(pooled)
        more += (
            abs(value(p[: len(a)], p[len(a) :]) - 0.5) >= abs(observed - 0.5) - 1e-12
        )
    return observed, (more + 1) / (PERMUTATIONS + 1)


def _l0(t):
    # comp ~ L / (L + L0) with one L0 for all types: the median of L (1 - comp) / comp; RMS error and R².
    length, comp = t["cable_um"], t["comp"]
    l0 = float(np.median(length * (1 - comp) / comp))
    fit = length / (length + l0)
    return (
        l0,
        float(np.sqrt(np.mean((comp - fit) ** 2))),
        float(1 - np.mean((comp - fit) ** 2) / np.var(comp)),
    )


GIANT_SCORES = {
    "cable_um": "Cable (µm)",
    "caliber": "Membrane per µm of cable (µm²/µm)",
    "comp": "Compartmentalization",
    "comp_beyond_area": "Compartmentalization beyond membrane area",
    "multi_output": "Multi-output share",
    "signals": "Effective signals",
    "flow_segregation": "Flow segregation (Schneider-Mizell)",
    "mixing_length_um": "Mixing length (µm)",
}


def _giant_findings(context):
    """Classic large cells: group contrast, correlations, left-right replication, per-type rows."""
    d = context["tables"]["giant"]
    amacrine = d["group"] == "amacrine-like"
    out = {
        "n": (int(amacrine.sum()), int((~amacrine).sum())),
        "types": len(set(d["type"])),
    }
    out["groups"] = {
        k: (
            float(np.median(d[k][amacrine])),
            float(np.median(d[k][~amacrine])),
            auc(d[k], amacrine, ~amacrine),
        )
        for k in GIANT_SCORES
    }
    measures = (
        "flow_segregation",
        "segregation",
        "mixing_length_um",
        "mincut_rel",
        "caliber",
    )
    out["beyond_area"] = {k: _rho(d["comp_beyond_area"], d[k]) for k in measures}
    out["beyond_area_within"] = {
        group: {
            k: _rho(d["comp_beyond_area"][m], d[k][m])
            for k in ("flow_segregation", "mixing_length_um", "caliber")
        }
        for group, m in (("amacrine-like", amacrine), ("tangential", ~amacrine))
    }
    pairs = []
    for tp in sorted(set(d["type"])):
        right_cells, left_cells = (
            np.flatnonzero((d["type"] == tp) & (d["side"] == side))
            for side in ("right", "left")
        )
        if len(right_cells) and len(left_cells):
            pairs.append((right_cells[0], left_cells[0]))
    keys = (
        "comp",
        "comp_beyond_area",
        "multi_output",
        "flow_segregation",
        "mixing_length_um",
    )
    out["left_right"] = {
        k: _rho([d[k][a] for a, _ in pairs], [d[k][b] for _, b in pairs]) for k in keys
    }
    out["left_right_n"] = len(pairs)
    t = by_type(d)
    group_of = dict(zip(d["type"], d["group"]))
    order = sorted(
        range(len(t["type"])),
        key=lambda i: (group_of[t["type"][i]], -t["multi_output"][i]),
    )
    out["rows"] = [
        (
            t["type"][i],
            group_of[t["type"][i]],
            int(t["measured"][i]),
            *(t[k][i] for k in GIANT_SCORES),
        )
        for i in order
    ]
    out["by_type"] = t
    out["group_of"] = group_of
    return out


def _paired(a, b, key, mask=None):
    # Values of key for the types present in both type tables (and in mask of a).
    index = {t: i for i, t in enumerate(b["type"])}
    shared = [
        (i, index[t])
        for i, t in enumerate(a["type"])
        if t in index and (mask is None or mask[i])
    ]
    return np.array([a[key][i] for i, _ in shared]), np.array(
        [b[key][j] for _, j in shared]
    )


def _units(t, scores, labels):
    # Scores and labels per evidence unit: subtypes of one unit (T4a-d, T5a-d, Dm3p/q/v) averaged.
    member = {sub: unit for unit, subs in _UNITS.items() for sub in subs}
    groups = {}
    for i, tp in enumerate(t["type"]):
        if labels[i]:
            groups.setdefault(member.get(tp, tp), []).append(i)
    keys = sorted(groups)
    return (
        np.array([np.mean(scores[groups[k]]) for k in keys]),
        np.array([labels[groups[k][0]] for k in keys]),
    )


def main_findings(context):
    """The statistics on the cell tables and type medians of the context (samples.context)."""
    right, left, controls = (
        context["types"]["right"],
        context["types"]["left"],
        context["controls"],
    )
    brain = context["tables"]["brain"]
    named = {t: i for i, t in enumerate(right["type"])}
    f = {
        "n_types": len(right["type"]),
        "n_cells": len(context["tables"]["right"]["rid"]),
    }
    f["n_left_types"], f["n_left_cells"] = len(left["type"]), len(
        context["tables"]["left"]["rid"]
    )
    wide = right["type_cells"] <= WIDE_FIELD_CELLS
    f["wide"], f["n_wide"] = wide, int(wide.sum())
    f["one_cell"], f["two_cells"] = int((right["measured"] == 1).sum()), int(
        (right["measured"] == 2).sum()
    )
    f["few_eligible"] = [
        t
        for i, t in enumerate(right["type"])
        if right["type_eligible"][i] < right["type_cells"][i] / 2
    ]

    # 1. The electrical measures agree by construction.
    for key in ("io_loss", "io_loss_shuffled", "io_loss_uniform"):
        f[f"comp_{key}"] = rho_ci(right, "comp", key)
        f[f"comp_{key}_left"] = _rho(left["comp"], left[key])
        f[f"comp_{key}_brain"] = _rho(brain["comp"], brain[key])
    cells = context["tables"]["right"]
    gap = cells["comp"] - cells["io_loss_uniform"]
    f["uniform_gap"], f["uniform_gap_median"] = float(np.max(np.abs(gap))), float(
        np.median(np.abs(gap))
    )
    f["comp_io_given_null"] = partial(
        right["comp"], right["io_loss"], [right["io_loss_shuffled"]]
    )
    excess = right["io_excess"]
    f["excess_median"], f["excess_q"] = float(np.median(excess)), np.percentile(
        excess, [25, 75]
    )
    f["excess_share"] = float(np.median(excess / right["io_loss"]))
    order = np.argsort(-excess)
    f["excess_top"] = [
        (right["type"][i], excess[i], right["segregation"][i]) for i in order[:6]
    ]
    f["excess_over"] = int((excess > EXCESS).sum())
    f["excess_segregation"] = rho_ci(right, "io_excess", "segregation")
    f["excess_comp"] = rho_ci(right, "io_excess", "comp")
    f["excess_left_right"] = _rho(*_paired(right, left, "io_excess"))

    # 2. The anatomical measures agree with each other, at different scales.
    pairs = [
        ("segregation", "emd_um"),
        ("segregation", "mincut_rel"),
        ("mixing_length_um", "segregation"),
        ("mixing_length_um", "mincut_rel"),
        ("flow_segregation", "segregation"),
    ]
    f["anatomy"] = {p: rho_ci(right, *p) for p in pairs}
    f["anatomy_left"] = {p: partial(left[p[0]], left[p[1]], _size(left)) for p in pairs}
    f["anatomy_wide"] = {p: rho_ci(right, *p, mask=wide) for p in pairs}
    scales = [
        (m, a) for m in ("mixing_2", "mixing_50") for a in ("mincut_rel", "segregation")
    ]
    f["scales"] = {p: partial(right[p[0]], right[p[1]], _size(right)) for p in scales}
    f["left_right"] = {
        k: _rho(*_paired(right, left, k))
        for k in (
            "comp",
            "io_excess",
            "multi_output",
            "segregation",
            "mixing_length_um",
            "mincut_rel",
            "emd_um",
        )
    }
    f["mixing_length_q"] = np.percentile(right["mixing_length_um"], [25, 50, 75])
    f["mixing_floor"] = int((right["mixing_length_um"] <= 1).sum())
    f["mixing_length_size"] = _rho(right["mixing_length_um"], right["cable_um"])
    f["segregation_size"] = _rho(right["segregation"], right["cable_um"])
    f["wide_at_floor"] = float(np.mean(right["segregation"][wide] < SEGREGATION_FLOOR))
    f["columnar_at_floor"] = float(
        np.mean(right["segregation"][~wide] < SEGREGATION_FLOOR)
    )
    floor = wide & (right["segregation"] < SEGREGATION_FLOOR)
    f["floor_n"] = int(floor.sum())
    f["floor_left_right"] = {
        k: _rho(*_paired(right, left, k, floor))
        for k in ("mixing_length_um", "segregation")
    }
    f["mixing_examples"] = [
        (t, right["mixing_length_um"][named[t]])
        for t in ("CT1", "Am1", "Dm9", "LPi15", "LPi09", "T4a", "Mi1", "Tm1", "Lawf2")
        if t in named
    ]
    f["relays"] = [
        (
            t,
            right["segregation"][named[t]],
            right["mincut_rel"][named[t]],
            right["mixing_length_um"][named[t]],
        )
        for t in ("LPi15", "LPi09", "LPi11")
        if t in named
    ]

    # 3. comp follows cable length.
    f["comp_cable"] = rho_ci(right, "comp", "cable_um", given_size=False)
    f["comp_cable_brain"] = _rho(brain["comp"], brain["cable_um"])
    f["l0"], f["l0_rms"], f["l0_r2"] = _l0(right)
    f["l0_constant_rms"] = float(np.std(right["comp"]))
    f["rm_ranks"] = _rho(right["comp_rm025"], right["comp_rm4"])
    f["rm_medians"] = [
        float(np.median(right[k])) for k in ("comp_rm025", "comp", "comp_rm4")
    ]
    f["rm_over_half"] = [
        float(np.mean(right[k] > 0.5)) for k in ("comp_rm025", "comp", "comp_rm4")
    ]
    maol = context["maol"]
    shared = [i for i, t in enumerate(right["type"]) if t in maol]
    m_comp = np.array([maol[right["type"][i]][0] for i in shared])
    m_cable = np.array([maol[right["type"][i]][1] for i in shared])
    f["maol_n"] = len(shared)
    f["maol_rho"] = _rho(right["comp"][shared], m_comp)
    f["maol_partial"] = partial(
        right["comp"][shared],
        m_comp,
        [np.log(right["cable_um"][shared]), np.log(m_cable)],
    )
    f["maol_lower"] = float(np.mean(m_comp < right["comp"][shared]))
    f["maol_flags"] = sum(1 for t in maol.values() if t[3])
    m_beyond = _residual(m_comp, [np.log(m_cable)])

    # 4. Electrical x anatomical.
    f["cross"] = {
        (e, a): rho_ci(right, e, a)
        for e in ("comp", "io_loss", "io_loss_shuffled", "io_excess", "multi_output")
        for a in ("segregation", "mixing_length_um", "mincut_rel", "emd_um")
    }
    f["cross_wide"] = {
        (e, a): rho_ci(right, e, a, mask=wide)
        for e in ("comp", "io_excess")
        for a in ("segregation", "mixing_length_um")
    }
    area = [np.log(right["area_um2"])]
    intermingling = (
        "segregation",
        "mixing_length_um",
        "mincut_rel",
        "emd_um",
        "mixing_2",
    )
    f["area_rho"] = _rho(right["comp"], right["area_um2"])
    f["by_area"] = {a: rho_ci(right, "comp", a, controls=area) for a in intermingling}
    f["by_area_wide"] = {
        a: rho_ci(right, "comp", a, mask=wide, controls=area) for a in intermingling
    }
    f["by_area_left"] = {
        a: partial(left["comp"], left[a], [np.log(left["area_um2"])])
        for a in intermingling
    }
    high_comp = right["comp"] >= np.median(right["comp"])
    mixed = right["segregation"] < np.median(right["segregation"])
    both, neither = high_comp & mixed, ~high_comp & ~mixed
    f["quadrants"] = (int(both.sum()), int(neither.sum()))
    f["quadrant_cable"] = [
        float(np.median(right["cable_um"][m])) for m in (both, neither)
    ]
    f["quadrant_auc"] = auc(right["cable_um"], both, neither)[0]
    comp_beyond = beyond_size(right, "comp")
    adj_high = comp_beyond >= np.median(comp_beyond)
    f["quadrants_adjusted"] = int((adj_high & mixed).sum())
    f["quadrants_expected"] = float(
        len(comp_beyond) * np.mean(adj_high) * np.mean(mixed)
    )
    f["comp_beyond"] = comp_beyond
    f["plane_rho"] = _rho(right["mixing_length_um"], comp_beyond)

    # 5. Literature labels.
    labels = {t: (lab, kind, ref) for t, lab, kind, ref in LABELS}
    label_of = np.array(
        [
            labels[t][0] if t in labels and labels[t][1] != "model" else ""
            for t in right["type"]
        ]
    )
    local, pooling = label_of == "local", label_of == "pooling"
    f["labels_n"] = (int(local.sum()), int(pooling.sum()))
    scores = {
        "Compartmentalization": right["comp"],
        "Cable length": right["cable_um"],
        "Synapse count": right["n_in"] + right["n_out"],
        "Compartmentalization beyond size": comp_beyond,
        "Multi-output share": right["multi_output"],
        "Segregation index (low = intermingled)": -right["segregation"],
        "Mixing length (short = intermingled)": -right["mixing_length_um"],
    }
    larger = right["type_cells"] <= LABEL_WIDE_CELLS
    unit_labels = np.where(local | pooling, label_of, "")
    f["auc"] = {}
    for name, score in scores.items():
        u_scores, u_labels = _units(right, score, unit_labels)
        f["auc"][name] = (
            auc(score, local, pooling),
            auc(u_scores, u_labels == "local", u_labels == "pooling"),
            auc(score, local & larger, pooling & larger),
        )
    f["units_n"] = tuple(
        int((_units(right, right["comp"], unit_labels)[1] == lab).sum())
        for lab in ("local", "pooling")
    )
    f["labels_wide_n"] = (int((local & larger).sum()), int((pooling & larger).sum()))
    f["labeled"] = [
        (
            t,
            *labels[t],
            right["comp"][named[t]],
            right["cable_um"][named[t]],
            comp_beyond[named[t]],
        )
        for t in labels
        if t in named
    ]
    voltage = {t: v[0] for t, v in labels.items() if v[1] == "voltage" and t in named}
    v_local = np.array([voltage.get(t) == "local" for t in right["type"]])
    v_pooling = np.array([voltage.get(t) == "pooling" for t in right["type"]])
    f["voltage_n"] = (int(v_local.sum()), int(v_pooling.sum()))
    f["voltage_auc"] = {
        k: auc(scores[k], v_local, v_pooling)[0]
        for k in (
            "Compartmentalization",
            "Cable length",
            "Compartmentalization beyond size",
        )
    }
    f["voltage_local_min"] = float(right["comp"][v_local].min())
    f["voltage_pooling_max"] = float(right["comp"][v_pooling].max())
    for t in ("Dm9", "Lawf2", "Y3"):
        rows = cells["type"] == t
        f[f"range_{t}"] = (
            float(cells["comp"][rows].min()),
            float(cells["comp"][rows].max()),
            float(right["comp"][named[t]]),
        )
    f["controls"] = [
        (t, controls["comp"][i], controls["cable_um"][i], int(controls["measured"][i]))
        for i, t in enumerate(controls["type"])
    ]
    f["controls_expected"] = [float(c / (c + f["l0"])) for c in controls["cable_um"]]

    # 6. What remains.
    share = right["multi_output"]
    f["multi_median"] = float(np.median(share))
    f["multi_one_output"] = [
        float(np.mean(right[k] < ONE_OUTPUT))
        for k in ("multi_output_rm025", "multi_output", "multi_output_rm4")
    ]
    f["multi_comp"] = rho_ci(right, "multi_output", "comp")
    order = np.argsort(-share)
    left_index = {t: i for i, t in enumerate(left["type"])}
    f["multi_top"] = [
        (
            right["type"][i],
            share[i],
            right["signals"][i],
            right["comp"][i],
            right["cable_um"][i],
            int(right["measured"][i]),
            (
                left["multi_output"][left_index[right["type"][i]]]
                if right["type"][i] in left_index
                else np.nan
            ),
        )
        for i in order[:12]
    ]
    longest = set(np.argsort(-right["cable_um"])[:12])
    f["multi_top_longest"] = sum(1 for i in order[:12] if i in longest)
    f["multi_left_right"] = f["left_right"]["multi_output"]
    big = brain["comp"] > HIGH_COMP
    one = brain["multi_output"] < ONE_OUTPUT
    random_part = brain["sample"] == "random"
    f["brain_n"], f["brain_random"] = len(brain["rid"]), int(random_part.sum())
    f["brain_big"], f["brain_big_one_output"] = int(big.sum()), int((big & one).sum())
    f["brain_random_big"], f["brain_random_big_one"] = int(
        (big & random_part).sum()
    ), int((big & one & random_part).sum())
    f["brain_multi_comp"] = _rho(brain["multi_output"], brain["comp"])
    f["brain_by_class"] = [
        (
            c,
            int((big & (brain["super_class"] == c)).sum()),
            int((big & one & (brain["super_class"] == c)).sum()),
        )
        for c in sorted(set(brain["super_class"]))
        if (big & (brain["super_class"] == c)).sum()
    ]
    seung = np.array([t in SEUNG_POOL or t in SEUNG_CANDIDATES for t in right["type"]])
    seung_dm = np.array([t in SEUNG_POOL for t in right["type"]])
    seung_cand = np.array([t in SEUNG_CANDIDATES for t in right["type"]])
    f["seung_n"] = int(seung.sum())
    f["seung_comp"] = (
        float(np.median(right["comp"][seung])),
        float(np.median(right["comp"][~seung])),
    )
    f["dm9_comp"] = float(right["comp"][named["Dm9"]])
    f["seung_at_dm9"] = int((right["comp"][seung] >= f["dm9_comp"]).sum())
    f["seung_beyond"] = auc(comp_beyond, seung, ~seung)
    f["seung_beyond_dm"] = auc(comp_beyond, seung_dm, ~seung)
    f["seung_beyond_cand"] = auc(comp_beyond, seung_cand, ~seung)
    f["seung_mixed"] = int((right["segregation"][seung] < SEGREGATION_FLOOR).sum())
    f["seung_mixed_others"] = float(
        np.mean(right["segregation"][~seung] < SEGREGATION_FLOOR)
    )
    f["seung_dm4"] = float(right["comp"][named["Dm4"]])
    f["seung_labeled"] = [
        (t, labels[t][0], right["comp"][named[t]])
        for t in right["type"][seung]
        if t in labels and labels[t][1] != "model"
    ]
    i = named["Dm13"]
    f["dm13"] = {
        "comp": right["comp"][i],
        "expected": right["cable_um"][i] / (right["cable_um"][i] + f["l0"]),
        "rank": int((comp_beyond < comp_beyond[i]).sum()) + 1,
        "radius": right["radius_um"][i],
        "radius_median": float(np.median(right["radius_um"])),
        "radius_rank": int((right["radius_um"] > right["radius_um"][i]).sum()) + 1,
        "rm025": right["comp_rm025"][i],
        "maol_rank": (
            int((m_beyond < m_beyond[shared.index(i)]).sum()) + 1
            if i in shared
            else None
        ),
    }

    f["giant"] = _giant_findings(context)
    f["caliber_ol"] = {}
    for side in ("right", "left"):
        t = context["types"][side]
        w = t["type_cells"] <= WIDE_FIELD_CELLS
        caliber = t["area_um2"][w] / t["cable_um"][w]
        f["caliber_ol"][side] = {
            k: partial(caliber, t[k][w], [s[w] for s in _size(t)])
            for k in ("segregation", "mixing_length_um", "multi_output")
        }

    # Statements of the paper that depend on signs: fail loudly if a recomputation flips them.
    assert f["comp_io_loss_shuffled"]["rho"] >= f["comp_io_loss"]["rho"] - 0.01
    assert abs(f["cross"][("comp", "segregation")]["partial"]) < 0.2
    assert (
        f["auc"]["Cable length"][0][0] >= f["auc"]["Compartmentalization"][0][0] - 0.02
    )
    assert f["excess_segregation"]["partial"] > 0
    assert f["seung_beyond"][1] > 0.05 and f["seung_beyond_dm"][0] < 0.5
    assert (
        f["by_area"]["emd_um"]["partial"] > 0
        and f["by_area"]["mixing_2"]["partial"] < 0
    )
    return f


def _num(v, fmt="+.2f"):
    # Number without a negative zero.
    text = format(v, fmt)
    return text.lstrip("+-") if float(text) == 0 else text


def _um(v):
    # A length in µm: "≤ 1" at the floor of the mixing length, one decimal below 10.
    return "≤ 1" if v <= 1 else f"{v:.1f}" if v < 10 else f"{v:,.0f}"


# The published segregation index (Schneider-Mizell et al. 2016), under its column name in the tables.
SEGREGATION = "flow_segregation"
# The network model of Lappalainen et al. (2024): its neurons, columns and cell types, and the names of its types (from
# the paper; static). It gives CT1 one compartment per column and neuropil and every other type one compartment.
LAPPALAINEN = {
    "neurons": 45669,
    "columns": 721,
    "names": (
        "R1 R2 R3 R4 R5 R6 R7 R8 L1 L2 L3 L4 L5 Lawf1 Lawf2 Am C2 C3 CT1 Mi1 Mi2 Mi3 Mi4 Mi9 Mi10 Mi11 Mi12 Mi13 Mi14 "
        "Mi15 T1 T2 T2a T3 T4a T4b T4c T4d T5a T5b T5c T5d Tm1 Tm2 Tm3 Tm4 Tm5Y Tm5a Tm5b Tm5c Tm9 Tm16 Tm20 Tm28 Tm30 "
        "TmY3 TmY4 TmY5a TmY9 TmY10 TmY13 TmY14 TmY15 TmY18"
    ).split(),
    # Their types that FlyWire names differently and the name mapping does not cover: the lamina amacrine cell and
    # the two types into which FlyWire divides TmY9.
    "aliases": {"Am": ("Lai",), "TmY9": ("TmY9q", "TmY9q__perp")},
}
# Projection neuron type with non-uniform voltage in Hao et al. (2026, preprint); the other control types are uniform.
NONUNIFORM_CONTROLS = ("LC14b",)
# Types labeled "mixed" (literature.LABELS) that are local by the rule of the paper (a measured signal differs between
# parts of the arbor): Y3 by voltage (Hao et al. 2026), LPi09 and LPi11 by the receptive fields of their boutons
# (Ammer et al. 2023). The other "mixed" types stay ambiguous.
LOCAL_BY_RULE = ("Y3", "LPi09", "LPi11")
# Sources left out of the label table: a prediction from wiring, not physiology.
NOT_PHYSIOLOGY = ("Seung2024a",)
# Units of Table S4 in which voltage was compared between sites of the arbor (multi-site imaging: Hao et al. 2026,
# preprint, as for the projection neurons; Yang et al. 2016). The other units were recorded at one site, whole-cell
# or by imaging, and are called pooling from receptive fields as wide as the arbor or summation over it (Lawf2:
# Tuthill et al. 2014; T4: Gruntman et al. 2018, Groschner et al. 2022; T5: Wienecke et al. 2018).
MULTISITE_VOLTAGE = ("CT1", "Dm9", "LMa1", "Y3", "Tm1")
# Toy arbors of Figure 3C: side branches (number, length in µm) on a trunk, one branch every 10 µm.
TOY_BRANCHES = 12
TOY_BRANCH_UM = 30
# Random assignments averaged for the mixing index of the intermingled toy arbor.
TOY_DRAWS = 100
# Cable lengths within this factor count as similar (size-matched comparisons of the giant cells).
MATCH_FACTOR = 1.5
# Exact permutation tests up to this many splits of the units.
EXACT_SPLITS = 20000
# Cells of the whole-brain sample drawn at random (samples.brain_cells), before the example cells are added.
RANDOM_CELLS = 200
# The cells drawn in Figures 1 and 2: type, FlyWire side annotation, the two principal axes of the skeleton that span the
# drawing, and the arrangement the cell stands for. Skeletons and synapse positions are read once and cached.
EXAMPLE_CELLS = (
    ("HSE", "right", (0, 1), "polarized", "inputs apart from outputs"),
    # The side annotation is that of the cell body: this is the CT1-cell of the right optic lobe, the one of the
    # main sample (further_findings checks it).
    ("CT1", "left", (1, 2), "intermingled", "inputs next to outputs"),
)
CELL_CACHE = f"{CACHE}/cells"
OTHER_THRESHOLDS = (0.2, 0.5)
# Colors that tell neighboring compartments apart (the set of the Neuron Biophysics applet of Codex).
COMPARTMENT_COLORS = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)


def _toy_arbor(
    design,
    branches=TOY_BRANCHES,
    branch_um=TOY_BRANCH_UM,
    gap_um=10,
    seed=0,
):
    """A comb-shaped toy arbor in 1 µm segments: a trunk with side branches and a synapse on every branch node.

    design: "intermingled" (random identities), "layered" (inputs on the proximal half of every branch, outputs
    on the distal half) or "polarized" (inputs on the first half of the branches, outputs on the rest). Returns
    the tree (parent, length, parents-first order), the input and output nodes, and the 2-D position of every node.
    """
    rng = np.random.default_rng(seed)
    parent, xy, inputs, outputs = [-1], [(0.0, 0.0)], [], []
    trunk = [0]
    # Positions are for drawing only: every edge is 1 µm long whatever its drawn length.
    for step in range(1, branches * gap_um + 1):
        parent.append(trunk[-1])
        xy.append((float(step), 4 * np.sin(step / 19.0)))
        trunk.append(len(parent) - 1)
    for b in range(branches):
        node = trunk[b * gap_um + gap_um // 2]
        # Branches leave to alternate sides, lean away from the middle of the trunk (where the cell body is
        # drawn) and bend a little.
        side = 1 if b % 2 == 0 else -1
        away = 1 if b >= branches / 2 else -1
        lean, bend = np.radians(62 + 9 * np.sin(1.7 * b)), np.radians(
            0.5 * np.cos(2.3 * b)
        )
        for step in range(1, branch_um + 1):
            parent.append(node)
            node = len(parent) - 1
            angle = side * (lean + bend * step)
            x, y = xy[parent[node]]
            xy.append((x + away * np.cos(angle), y + np.sin(angle)))
            if design == "intermingled":
                is_input = rng.random() < 0.5
            elif design == "layered":
                is_input = step <= branch_um // 2
            else:
                is_input = b < branches // 2
            (inputs if is_input else outputs).append(node)
    parent = np.array(parent)
    length = np.where(parent < 0, 0.0, 1.0)
    return (
        parent,
        length,
        np.arange(len(parent)),
        np.array(inputs),
        np.array(outputs),
        np.array(xy),
    )


def _toy_measures(design, scales):
    # The anatomical measures of one toy arbor, with the functions used for the cells.
    def arbor_pairs(seed):
        arbor = _toy_arbor(design, seed=seed)
        parent, length, order, inputs, outputs, _ = arbor
        return arbor, sampled_pairs(
            TreeDistances(parent, length, order),
            inputs,
            outputs,
            np.random.default_rng(0),
            MAX_PAIR_SYNAPSES,
        )

    (parent, length, order, inputs, outputs, xy), pairs = arbor_pairs(0)
    # One random assignment is noisy at short distances: the curve of the random arbor is a mean over assignments.
    seeds = range(TOY_DRAWS if design == "intermingled" else 1)
    curve = np.mean([mixing_index(arbor_pairs(s)[1], scales) for s in seeds], axis=0)
    n_in, n_out = (
        np.bincount(nodes, minlength=len(parent)).astype(float)
        for nodes in (inputs, outputs)
    )
    return {
        "parent": parent,
        "xy": xy,
        # Where the cell body is drawn: the middle of the trunk, whose nodes come first.
        "soma": xy[(len(parent) - len(inputs) - len(outputs)) // 2],
        "inputs": inputs,
        "outputs": outputs,
        "curve": curve,
        "mixing_length_um": mixing_length(pairs),
        "segregation": flow_segregation(parent, order, n_in, n_out),
        "mincut_rel": min_cuts(parent, order, n_in, n_out)
        / min(len(inputs), len(outputs)),
    }


def _deviation(comp, cable_um, l0):
    # Distance of comp from the size rule comp = L / (L + L0), in logits: logit(comp) - ln(L / L0).
    return np.log(comp / (1 - comp)) - np.log(cable_um / l0)


def _auc(a, b):
    # Probability that a value of a exceeds a value of b (ties count half).
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])).mean())


def _auc_test(a, b):
    """AUC of a above b, its 95% bootstrap interval (units resampled within the two groups) and a two-sided
    permutation p: exact when the units can be split in at most EXACT_SPLITS ways, else sampled.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    observed = _auc(a, b)
    boot = [
        _auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(BOOTSTRAP)
    ]
    pooled = np.concatenate([a, b])
    if math.comb(len(pooled), len(a)) <= EXACT_SPLITS:
        splits = []
        for first in itertools.combinations(range(len(pooled)), len(a)):
            mask = np.zeros(len(pooled), bool)
            mask[list(first)] = True
            splits.append(_auc(pooled[mask], pooled[~mask]))
        p = float(
            np.mean(np.abs(np.array(splits) - 0.5) >= abs(observed - 0.5) - 1e-12)
        )
    else:
        more = 0
        for _ in range(PERMUTATIONS):
            q = rng.permutation(pooled)
            more += (
                abs(_auc(q[: len(a)], q[len(a) :]) - 0.5) >= abs(observed - 0.5) - 1e-12
            )
        p = (more + 1) / (PERMUTATIONS + 1)
    return {"auc": observed, "ci": np.percentile(boot, [2.5, 97.5]), "p": p}


def _label_units(right):
    """Published physiology by evidence unit, under the rule of the paper: {unit: (label, evidence, member types,
    reference keys)}. Labels: "local", "pooling", "ambiguous"; subtypes that one source labels together are one
    unit (T4, T5, Dm3); labels from passive models are left out."""
    member = {sub: unit for unit, subs in _UNITS.items() for sub in subs}
    names = set(right["type"])
    units = {}
    for tp, label, kind, source in LABELS:
        if kind == "model" or tp not in names:
            continue
        if tp in LOCAL_BY_RULE:
            label = "local"
        label = "ambiguous" if label == "mixed" else label
        keys = [k for k in _source_keys(source) if k not in NOT_PHYSIOLOGY]
        unit = units.setdefault(member.get(tp, tp), (label, kind, [], keys))
        unit[2].append(tp)
    return units


def _physiology_findings(context, f, units):
    """Tests of the model against published physiology, by evidence unit: all labeled units, and the units with
    voltage evidence together with the projection neurons imaged by Hao et al. (2026).
    """
    right, controls = context["types"]["right"], context["controls"]
    named = {tp: i for i, tp in enumerate(right["type"])}
    control = {tp: i for i, tp in enumerate(controls["type"])}
    scores = {
        "comp": right["comp"],
        "cable_um": right["cable_um"],
        "multi_output": right["multi_output"],
        "beyond": f["comp_beyond"],
        "cells": -right["type_cells"],
    }

    def value(key, unit):
        # A unit's value: the mean of the medians of its member types.
        return float(np.mean([scores[key][named[tp]] for tp in units[unit][2]]))

    local = [u for u, v in units.items() if v[0] == "local"]
    pooling = [u for u, v in units.items() if v[0] == "pooling"]
    out = {"n": (len(local), len(pooling))}
    out["all"] = {
        key: _auc_test([value(key, u) for u in local], [value(key, u) for u in pooling])
        for key in scores
    }
    # Median mixing length of the local and of the pooling units (a unit: the mean of its member types).
    out["mixing_medians_um"] = [
        float(
            np.median(
                [
                    np.mean(
                        [right["mixing_length_um"][named[tp]] for tp in units[u][2]]
                    )
                    for u in group
                ]
            )
        )
        for group in (local, pooling)
    ]
    # The difference between comp and cable length, on the same resamples of the units.
    rng = np.random.default_rng(0)
    groups = {
        key: (
            np.array([value(key, u) for u in local]),
            np.array([value(key, u) for u in pooling]),
        )
        for key in ("comp", "cable_um")
    }
    differences = []
    for _ in range(BOOTSTRAP):
        i, j = rng.integers(0, len(local), len(local)), rng.integers(
            0, len(pooling), len(pooling)
        )
        differences.append(
            _auc(groups["comp"][0][i], groups["comp"][1][j])
            - _auc(groups["cable_um"][0][i], groups["cable_um"][1][j])
        )
    out["difference"] = (
        out["all"]["comp"]["auc"] - out["all"]["cable_um"]["auc"],
        np.percentile(differences, [2.5, 97.5]),
    )

    # Voltage evidence: local and pooling units with voltage recordings, and the projection neurons.
    rows = []
    for unit, (label, kind, members, keys) in units.items():
        if kind == "voltage" and label != "ambiguous":
            values = {
                key: float(np.mean([right[key][named[tp]] for tp in members]))
                for key in (
                    "comp",
                    "cable_um",
                    "multi_output",
                    "comp_rm025",
                    "comp_rm4",
                )
            }
            rows.append(
                (
                    unit,
                    label == "local",
                    keys,
                    values,
                    unit in MULTISITE_VOLTAGE,
                )
            )
    for tp in CONTROL_TYPES:
        values = {
            key: float(controls[key][control[tp]])
            for key in ("comp", "cable_um", "multi_output", "comp_rm025", "comp_rm4")
        }
        rows.append((tp, tp in NONUNIFORM_CONTROLS, ["Hao2026"], values, True))
    rows.sort(key=lambda row: (not row[1], -row[3]["comp"]))
    assert set(MULTISITE_VOLTAGE) <= {row[0] for row in rows}
    out["voltage_rows"] = rows
    out["voltage_n"] = (sum(r[1] for r in rows), sum(not r[1] for r in rows))
    out["voltage"] = {
        key: _auc_test(
            [r[3][key] for r in rows if r[1]], [r[3][key] for r in rows if not r[1]]
        )
        for key in ("comp", "cable_um", "multi_output", "comp_rm025", "comp_rm4")
    }
    # The same among the units in which voltage was compared between sites of the arbor.
    multisite = [r for r in rows if r[4]]
    out["multisite_n"] = (
        sum(r[1] for r in multisite),
        sum(not r[1] for r in multisite),
    )
    out["multisite"] = {
        key: _auc_test(
            [r[3][key] for r in multisite if r[1]],
            [r[3][key] for r in multisite if not r[1]],
        )
        for key in ("comp", "cable_um", "multi_output")
    }

    # The projection neurons among the visual projection cells of the whole-brain sample, by deviation.
    brain = context["tables"]["brain"]
    projection = brain["super_class"] == "visual_projection"
    reference = _deviation(
        brain["comp"][projection], brain["cable_um"][projection], f["l0"]
    )
    out["projection_n"] = int(projection.sum())
    out["projection_percentile"] = {
        tp: float(
            np.mean(
                reference
                < _deviation(
                    controls["comp"][control[tp]],
                    controls["cable_um"][control[tp]],
                    f["l0"],
                )
            )
        )
        for tp in CONTROL_TYPES
    }
    return out


def _large_cell_findings(context, f):
    """Giant cells by type (medians over both sides): the two hand-picked groups, their deviation from the size
    rule of the optic lobe types, and their compartmentalization against optic lobe types of similar length.
    """
    right = context["types"]["right"]
    t = dict(f["giant"]["by_type"])
    amacrine = np.array(
        [f["giant"]["group_of"][tp] == "amacrine-like" for tp in t["type"]]
    )
    t["deviation"] = _deviation(t["comp"], t["cable_um"], f["l0"])
    # Membrane area per µm of cable as the diameter of a cylinder with that surface.
    t["diameter_um"] = t["caliber"] / np.pi
    matched, percentile = [], []
    for tp, cable, comp in zip(t["type"], t["cable_um"], t["comp"]):
        similar = (right["type"] != tp) & (
            np.abs(np.log(right["cable_um"] / cable)) < np.log(MATCH_FACTOR)
        )
        matched.append(int(similar.sum()))
        percentile.append(
            float(np.mean(right["comp"][similar] < comp)) if similar.any() else np.nan
        )
    t["matched"], t["percentile"] = np.array(matched), np.array(percentile)
    keys = (
        "cable_um",
        "diameter_um",
        "comp",
        "multi_output",
        "multi_output_rm025",
        "multi_output_rm4",
        SEGREGATION,
        "mixing_length_um",
    )
    out = {
        "t": t,
        "n": (int(amacrine.sum()), int((~amacrine).sum())),
        "amacrine": amacrine,
        "medians": {
            k: (float(np.median(t[k][amacrine])), float(np.median(t[k][~amacrine])))
            for k in keys
        },
        "lowest": int((t["percentile"][~amacrine] == 0).sum()),
        "diameter": rho_ci(t, "deviation", "diameter_um", given_size=False),
        "diameter_radius": _rho(t["diameter_um"], t["radius_um"]),
    }
    index = {tp: i for i, tp in enumerate(t["type"])}
    out["ch"] = [index["DCH"], index["VCH"]]
    return out


def _size_fit(t):
    """How well measures of cell size predict κ across types (type medians).

    rule: R² of κ = x / (x + x0) with x the cable length, the surface area or the volume of the cell (x0 as in _l0).
    exponents: least-squares fit of logit κ on ln L and ln d, with d the equivalent diameter.
    r2: R² of κ from the fits of logit κ on ln L alone, and on ln L, ln area and ln volume.
    """
    comp, cable = t["comp"], t["cable_um"]
    logit, variance = np.log(comp / (1 - comp)), np.var(comp)

    def fit(*columns):
        design = np.column_stack([np.ones(len(comp))] + [np.log(c) for c in columns])
        beta = np.linalg.lstsq(design, logit, rcond=None)[0]
        predicted = 1 / (1 + np.exp(-design @ beta))
        return beta[1:], float(1 - np.mean((comp - predicted) ** 2) / variance)

    return {
        "rule": {
            key: _l0({"cable_um": t[key], "comp": comp})[2]
            for key in ("cable_um", "area_um2", "volume_um3")
        },
        "exponents": [float(b) for b in fit(cable, t["area_um2"] / cable / np.pi)[0]],
        "r2": (fit(cable)[1], fit(cable, t["area_um2"], t["volume_um3"])[1]),
    }


# Giants by rule: optic lobe types with at most this many cells per optic lobe and at least this much cable (mm).
GIANT_CELLS = 2
GIANT_CABLE_MM = 15
# Families of related giant types (by prefix of the name; DCH and VCH are the CH-cells).
GIANT_FAMILIES = ("HS", "VS", "LPi", "Li", "Sm", "Pm")


def _giant_family(tp):
    if tp in ("DCH", "VCH"):
        return "CH"
    return next((prefix for prefix in GIANT_FAMILIES if tp.startswith(prefix)), tp)


def _holm(pvalues):
    """Holm-adjusted p-values, in the order given."""
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def _robustness_findings(context, f, p):
    """The electrical measures under other assumptions (robustness), by cell type: lower membrane resistances,
    thin neurites with half and twice their radius, 10 and 50 Hz, the electrical footprint of an input site; the
    giants by a rule and by family; and the tests against recordings corrected for their number.
    """
    right, tables = context["types"]["right"], context["tables"]
    rids = sorted({int(r) for name in ("right", "giant") for r in tables[name]["rid"]})
    measured, errors = robustness(rids, context["version"])
    assert not errors, errors[:3]
    keys = [k for k in next(iter(measured.values())) if k != "rid"]

    def medians(table, names):
        # Type medians of every measure over the cells of the table, in the order of names.
        rows = {}
        for rid, tp in zip(table["rid"], table["type"]):
            rows.setdefault(tp, []).append(measured[int(rid)])
        return {
            k: np.array([np.median([r[k] for r in rows[tp]]) for tp in names])
            for k in keys
        }

    large = p["large"]
    giants = list(large["t"]["type"])
    ol, lt = medians(tables["right"], list(right["type"])), medians(
        tables["giant"], giants
    )
    amacrine = np.asarray(large["amacrine"])
    thick = np.array([tp[:2] in ("HS", "VS") for tp in giants])
    between = ~amacrine & ~thick
    out = {"cells": len(measured), "ol": ol, "giants": lt, "between": between}
    # The default membrane resistance of this run against the measures of the paper (the skeletons are the same).
    out["check"] = float(np.abs(ol["comp"] - right["comp"]).max())

    span = lambda values: (float(np.min(values)), float(np.max(values)))
    out["rm"] = {}
    for factor in ROBUST_RM_FACTORS + (1.0,):
        suffix = "" if factor == 1 else f"_rm{factor}"
        comp, multi = lt["comp" + suffix], lt["multi_output" + suffix]
        out["rm"][factor] = {
            "over_half": int((ol["comp" + suffix] > HIGH_COMP).sum()),
            "multi_types": int((ol["multi_output" + suffix] >= ONE_OUTPUT).sum()),
            "rank": _rho(ol["comp" + suffix], ol["comp"]),
            "thick_comp": span(comp[thick]),
            "thick_multi": span(multi[thick]),
            "amacrine_comp": span(comp[amacrine]),
            "amacrine_multi": span(multi[amacrine]),
            "between_multi": span(multi[between]),
        }
        # The two designs stay apart.
        assert (
            multi[thick].max() < multi[amacrine].min()
            and comp[thick].max() < comp[amacrine].min()
        )
    out["load"] = {}
    for ps in SYNAPSE_LOADS_PS:
        comp, multi = lt[f"comp_load{ps}"], lt[f"multi_output_load{ps}"]
        out["load"][ps] = {
            "share": float(np.median(ol[f"load{ps}_share"])),
            "thick_share": span(lt[f"load{ps}_share"][thick]),
            "over_half": int((ol[f"comp_load{ps}"] > HIGH_COMP).sum()),
            "rank": _rho(ol[f"comp_load{ps}"], ol["comp"]),
            "thick_comp": span(comp[thick]),
            "thick_multi": span(multi[thick]),
            "amacrine_multi": span(multi[amacrine]),
            "between_multi": span(multi[between]),
        }
        assert multi[thick].max() < multi[amacrine].min()
    # The mixing length read at other levels of the mixing index; at the level of the paper it is that of the paper.
    assert np.allclose(
        ol[f"mixing_length_um_{MIXING_LEVEL}"], right["mixing_length_um"]
    )
    out["mixing"] = {}
    for level in MIXING_LEVELS:
        key = f"mixing_length_um_{level}"
        out["mixing"][level] = {
            "rank": _rho(ol[key], right["mixing_length_um"]),
            "rank_giants": _rho(lt[key], lt[f"mixing_length_um_{MIXING_LEVEL}"]),
            "amacrine": span(lt[key][amacrine]),
            "thick": span(lt[key][thick]),
        }
    # The membrane resistance at which the model of Mi1 loses half of the voltage between inputs and outputs.
    i = list(right["type"]).index("Mi1")
    factors = np.array(ROBUST_RM_FACTORS + (1.0,))
    losses = np.array(
        [ol["io_loss" + ("" if x == 1 else f"_rm{x}")][i] for x in factors]
    )
    assert (np.diff(losses) < 0).all() and losses[0] > 0.5 > losses[-1]
    out["mi1_rm"] = float(
        np.exp(np.interp(0.5, losses[::-1], np.log(factors[::-1]))) * model.RM / 1000
    )
    # Thin neurites with half and with twice their radius.
    out["thin_share"] = float(np.median(ol["thin_cable_share"]))
    out["thin"] = {}
    for name in ("half", "double"):
        comp, multi = lt[f"comp_thin_{name}"], lt[f"multi_output_thin_{name}"]
        l0, _, r2 = _l0(
            {"cable_um": right["cable_um"], "comp": ol[f"comp_thin_{name}"]}
        )
        out["thin"][name] = {
            "rank": _rho(ol[f"comp_thin_{name}"], ol["comp"]),
            "l0": l0,
            "r2": r2,
            "thick_comp": span(comp[thick]),
            "amacrine_comp": span(comp[amacrine]),
            "thick_multi": float(multi[thick].max()),
            "amacrine_multi": float(multi[amacrine].min()),
        }
        assert multi[thick].max() < multi[amacrine].min()
    # Coupling at 10 and 50 Hz. At 0 Hz the tree products must give the comp of the solver.
    assert np.allclose(ol["comp_0hz"], ol["comp"], atol=1e-6)
    out["hz"] = {
        hz: {
            "rank": _rho(ol[f"comp_{hz}hz"], ol["comp"]),
            "over_half": int((ol[f"comp_{hz}hz"] > HIGH_COMP).sum()),
            "thick": span(lt[f"comp_{hz}hz"][thick]),
            "amacrine": span(lt[f"comp_{hz}hz"][amacrine]),
            "between": span(lt[f"comp_{hz}hz"][between]),
        }
        for hz in FREQUENCIES_HZ[1:]
    }
    # The electrical footprint of an input site.
    low = f"_rm{FOOTPRINT_RM_FACTOR}"
    out["footprint"] = {
        suffix: {
            group: {
                "reach": span(lt["footprint_reach_um" + suffix][mask]),
                "outputs": span(lt["footprint_outputs" + suffix][mask]),
                "cable": span(
                    (lt["footprint_cable_um" + suffix] / lt["cable_um"])[mask]
                ),
                "cable_median": float(
                    np.median(
                        (lt["footprint_cable_um" + suffix] / lt["cable_um"])[mask]
                    )
                ),
                "reach_median": float(
                    np.median(lt["footprint_reach_um" + suffix][mask])
                ),
            }
            for group, mask in (
                ("amacrine", amacrine),
                ("thick", thick),
                ("between", between),
            )
        }
        for suffix in ("", low)
    }
    out["footprint_low"] = low
    # Giants by a rule, among the optic lobe types.
    names = list(right["type"])
    rule = [
        tp
        for tp, cells, cable in zip(names, right["type_cells"], right["cable_um"])
        if cells <= GIANT_CELLS and cable >= 1000 * GIANT_CABLE_MM
    ]
    hand = [tp for tp, a in zip(giants, amacrine) if a]
    extra = sorted(set(rule) - set(hand))
    assert not set(hand) - set(rule)
    rows = [names.index(tp) for tp in extra]
    out["rule"] = {
        "types": len(rule),
        "extra": extra,
        "extra_comp": span(right["comp"][rows]),
        "extra_multi": span(right["multi_output"][rows]),
    }
    # Deviation from the size rule against thickness: within each group, and with related types merged.
    t = large["t"]
    deviation, diameter = np.asarray(t["deviation"]), np.asarray(t["diameter_um"])
    out["within"] = (
        _rho(deviation[amacrine], diameter[amacrine]),
        _rho(deviation[~amacrine], diameter[~amacrine]),
    )
    families = sorted({_giant_family(tp) for tp in giants})
    member = np.array([_giant_family(tp) for tp in giants])
    fd = np.array([np.median(deviation[member == g]) for g in families])
    fa = np.array([np.median(diameter[member == g]) for g in families])
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(families), len(families))
        if len(set(i)) > 2:
            draws.append(_rho(fd[i], fa[i]))
    out["family"] = {
        "n": len(families),
        "rho": _rho(fd, fa),
        "ci": np.nanpercentile(draws, [2.5, 97.5]),
    }
    # The tests against recordings, corrected for their number (Holm).
    tests = []

    def collect(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "p" and isinstance(value, (float, np.floating)):
                    tests.append((path, float(value)))
                else:
                    collect(value, path + (key,))

    collect(p["physiology"], ())
    adjusted = _holm([pv for _, pv in tests])
    out["holm"] = {
        "n": len(tests),
        **{path: float(a) for (path, _), a in zip(tests, adjusted)},
    }
    return out


# The fewest synapses of a cell in a neuropil for its arbor there to be compared with its other arbors.
ARBOR_SYNAPSES = 20


def _arbor_index(context, tp):
    """The analog of the Electrical Uniformity Index between the arbors of a cell type in different neuropils, as
    the recordings compare them: for every ordered pair of neuropils, A is the mean share of a voltage change at an
    input synapse in the first that arrives at the synapses in the second, and the index is 2A / (1 + A). Returns
    the smallest and the largest of the type's medians over its sampled cells, and the neuropils.
    """

    def neuropil(layer):
        # "M3 (R)" is in the medulla "M", "LO5B (R)" in the lobula "LO", "LOP2 (R)" in the lobula plate "LOP".
        return re.match("[A-Za-z]*", layer).group(0)

    cells, version = context["tables"]["right"], context["version"]
    values = collections.defaultdict(list)
    for rid in cells["rid"][cells["type"] == tp]:
        morphology, edges, root = skeletons.cell_skeleton(
            FAFB_DATASET, version, int(rid), SKELETON
        )
        sites = {}
        for direction in ("in", "out"):
            points = skeletons.synapse_points(
                skeletons.synapses_by_partner(
                    FAFB_DATASET, version, int(rid), direction
                )
            )
            layers = layer_names(np.asarray(points) / skeletons.COORD_SCALE)
            sites[direction] = (
                skeletons.nearest_nodes(points, morphology[:, 2:5]),
                np.array([neuropil(layer) for layer in layers]),
            )

        def counts(direction, name):
            nodes, where = sites[direction]
            return np.bincount(nodes[where == name], minlength=len(morphology)).astype(
                float
            )

        names = sorted(
            name
            for name in set(sites["in"][1]) | set(sites["out"][1])
            if name
            and (counts("in", name) + counts("out", name)).sum() >= ARBOR_SYNAPSES
        )
        for a, b in itertools.permutations(names, 2):
            source, target = counts("in", a), counts("in", b) + counts("out", b)
            if source.sum() and target.sum():
                arriving = (
                    1
                    - whole_skeleton_electrics(morphology, edges, root, source, target)[
                        "io_loss"
                    ]
                )
                values[a, b].append(2 * arriving / (1 + arriving))
    medians = {pair: float(np.median(v)) for pair, v in values.items()}
    return {
        "low": min(medians.values()),
        "high": max(medians.values()),
        "neuropils": sorted({name for pair in medians for name in pair}),
    }


def _network_findings(context):
    """The nodes that a network model of the right optic lobe needs when every neuron is given one node per
    electrical compartment (the median count of the sampled cells of its type), at each membrane resistance: the
    types with one compartment and with several, by their share of the types, neurons and synapses; how much
    voltage the types with one compartment lose; the types with published local signals among them; and the cell
    types of Lappalainen et al. (2024) with several compartments.
    """
    cells = context["tables"]["right"]
    measured, errors = compartments(cells["rid"], context["version"])
    assert not errors, errors[:3]
    types = sorted(set(cells["type"]))
    count = {tp: int(cells["type_cells"][cells["type"] == tp][0]) for tp in types}
    neurons = sum(count.values())

    def of_type(key, tp):
        return float(np.median(cells[key][cells["type"] == tp]))

    # Per type: the synapses of all its cells and the input-output loss of its median cell.
    synapses = {tp: int(cells["type_synapses"][cells["type"] == tp][0]) for tp in types}
    loss = {tp: of_type("io_loss", tp) for tp in types}
    out = {"neurons": neurons, "types": len(types), "by_rm": []}
    for k, factor in enumerate(COMPARTMENT_RM_FACTORS):
        median = {
            tp: float(
                np.median(
                    [measured[int(r)][k] for r in cells["rid"][cells["type"] == tp]]
                )
            )
            for tp in types
        }
        single = [tp for tp in types if median[tp] <= 1]
        several = [tp for tp in types if median[tp] > 1]
        out["by_rm"].append(
            {
                "factor": factor,
                "median": median,
                "single": single,
                "several": several,
                "single_cells": sum(count[tp] for tp in single) / neurons,
                # The types with several compartments that are wide-field types.
                "several_wide": sum(count[tp] <= WIDE_FIELD_CELLS for tp in several),
                "several_cells": sum(count[tp] for tp in several) / neurons,
                "several_synapses": sum(synapses[tp] for tp in several)
                / sum(synapses.values()),
                "nodes": sum(count[tp] * median[tp] for tp in types),
            }
        )

    # How much the choice of the median matters: the nodes with the mean count of a type instead, at each membrane
    # resistance, and the types with several compartments by their cell with the fewest and with the most (default).
    def by_cells(statistic, k):
        return {
            tp: float(
                statistic(
                    [measured[int(r)][k] for r in cells["rid"][cells["type"] == tp]]
                )
            )
            for tp in types
        }

    out["sensitivity"] = {
        "mean_nodes": max(
            abs(
                sum(count[tp] * v for tp, v in by_cells(np.mean, k).items())
                / row["nodes"]
                - 1
            )
            for k, row in enumerate(out["by_rm"])
        ),
        "several": [
            sum(v > 1 for v in by_cells(statistic, 0).values())
            for statistic in (np.min, np.max)
        ],
    }
    # Their types by the FlyWire types that carry their names (the names of the male optic lobe datasets).
    carried = collections.defaultdict(set)
    # A FlyWire type without a mapping carries its own name; a mapped one does not, since the same name can be
    # another type there.
    for tp in types:
        info = type_names().get(tp)
        for target in info["targets"] if info else (tp,):
            carried[target].add(tp)
    for name, aliases in LAPPALAINEN["aliases"].items():
        carried[name].update(tp for tp in aliases if tp in types)
    matched = [name for name in LAPPALAINEN["names"] if carried.get(name)]
    # Of their types, those with several compartments at each membrane resistance: the ones that come new.
    several, seen = [], set()
    for row in out["by_rm"]:
        now = {tp for name in matched for tp in carried[name] if row["median"][tp] > 1}
        several.append(sorted(now - seen))
        seen |= now
    out["lappalainen"] = {
        "matched": len(matched),
        "unmatched": [name for name in LAPPALAINEN["names"] if name not in matched],
        "several": several,
    }
    # Without the repair of the skeletons, at the default membrane resistance: the nodes, and the count of CT1.
    plain, errors = compartments(
        cells["rid"], context["version"], skeletons.UNREPAIRED_SKELETON
    )
    assert not errors, errors[:3]
    plain_median = {
        tp: float(
            np.median([plain[int(r)][0] for r in cells["rid"][cells["type"] == tp]])
        )
        for tp in types
    }
    out["unrepaired"] = {
        "nodes": sum(count[tp] * plain_median[tp] for tp in types),
        "ct1": plain_median["CT1"],
    }
    # One compartment is not one voltage: the input-output loss of the types with one compartment at the default.
    single = out["by_rm"][0]["single"]
    out["single_loss"] = {
        "median": float(np.median([loss[tp] for tp in single])),
        "over_half": sum(loss[tp] > 0.5 for tp in single),
    }
    # The types with published local signals that have one compartment at the default, with their counts.
    local = sorted(
        tp
        for label, _, members, _ in _label_units(context["types"]["right"]).values()
        if label == "local"
        for tp in members
        if tp in single
    )
    out["local_single"] = {
        tp: [row["median"][tp] for row in out["by_rm"]] for tp in local
    }
    return out


def further_findings(context, f):
    """The further statistics of the paper, from the context and the main findings (f)."""
    right, left = context["types"]["right"], context["types"]["left"]
    brain, cells = context["tables"]["brain"], context["tables"]["right"]
    named = {tp: i for i, tp in enumerate(right["type"])}
    seg = SEGREGATION
    rm_keys = (
        ("comp_rm025", "multi_output_rm025"),
        ("comp", "multi_output"),
        ("comp_rm4", "multi_output_rm4"),
    )
    p = {}

    # comp is never below the loss with uniform synapses (geometric vs arithmetic mean of the two voltage ratios).
    gap = cells["comp"] - cells["io_loss_uniform"]
    p["bound"] = (int((gap >= 0).sum()), len(gap), float(gap.max()))

    # The size rule at each membrane resistance.
    p["l0_rm"] = [
        _l0({"cable_um": right["cable_um"], "comp": right[k]})[0] for k, _ in rm_keys
    ]
    p["radius_q"] = np.percentile(right["radius_um"], [25, 75])
    # Ranks of comp when the membrane resistance differs between types: each type at one of the three values.
    rng = np.random.default_rng(0)
    stack = np.stack([right[k] for k, _ in rm_keys])
    columns = np.arange(stack.shape[1])
    draws = [
        _rho(stack[rng.integers(0, len(stack), len(columns)), columns], right["comp"])
        for _ in range(BOOTSTRAP)
    ]
    p["rm_random"] = (float(np.median(draws)), np.percentile(draws, [2.5, 97.5]))
    p["rm_counts"] = {
        "comp": [int((right[k] > HIGH_COMP).sum()) for k, _ in rm_keys],
        "multi": [int((right[k] >= ONE_OUTPUT).sum()) for _, k in rm_keys],
    }
    p["comp_left"] = _paired(right, left, "comp")

    # Anatomical measures against each other (given size), on toy arbors, and between the optic lobes.
    pairs = (
        ("mixing_length_um", seg),
        ("mixing_length_um", "mincut_rel"),
        (seg, "mincut_rel"),
    )
    p["anatomy"] = {pair: rho_ci(right, *pair) for pair in pairs}
    p["size"] = {
        k: _rho(right[k], right["cable_um"]) for k in (seg, "mixing_length_um")
    }
    wide = f["wide"]
    p["wide_segregation_q"] = np.percentile(right[seg][wide], [25, 75])
    p["wide_mixing_q"] = np.percentile(right["mixing_length_um"][wide], [10, 90])
    p["wide_segregation_q90"] = np.percentile(right[seg][wide], [10, 90])
    p["left_right"] = {
        k: _rho(*_paired(right, left, k))
        for k in (
            "comp",
            "io_excess",
            "multi_output",
            "mixing_length_um",
            "mincut_rel",
            seg,
        )
    }
    p["mixing_pairs"] = _paired(right, left, "mixing_length_um"), _paired(
        right, left, "mixing_length_um", wide
    )
    p["toy_scales"] = np.logspace(0, 3, 61)
    p["toys"] = {
        design: _toy_measures(design, p["toy_scales"])
        for design in ("intermingled", "layered", "polarized")
    }
    p["excess"] = rho_ci(right, "io_excess", seg)

    # comp against the two anatomical measures by sample and control set (Figure S4).
    samples = {"right": right, "left": left, "brain": brain}
    p["joint"] = {}
    for name, t in samples.items():
        controls = {"size": _size(t), "cable": [np.log(t["cable_um"])]}
        if "area_um2" in t:
            controls["area"] = [np.log(t["area_um2"])]
        for a in (seg, "mixing_length_um"):
            for control, values in controls.items():
                p["joint"][(name, a, control)] = rho_ci(t, "comp", a, controls=values)
    p["joint_range"] = {
        a: (
            min(r["partial"] for (_, b, _), r in p["joint"].items() if b == a),
            max(r["partial"] for (_, b, _), r in p["joint"].items() if b == a),
        )
        for a in (seg, "mixing_length_um")
    }
    classes = [
        c
        for c in sorted(set(brain["super_class"]))
        if (brain["super_class"] == c).sum() >= 30
    ]
    by_class = []
    for c in classes:
        t = {k: np.asarray(v)[brain["super_class"] == c] for k, v in brain.items()}
        by_class.append(partial(t["comp"], t[seg], _size(t)))
    p["joint_classes"] = (len(classes), min(by_class), max(by_class))
    high = right["comp"] >= np.median(right["comp"])
    low_seg = right[seg] < np.median(right[seg])
    p["quadrants"] = (
        int((high & low_seg).sum()),
        int((~high & ~low_seg).sum()),
        _auc(right["cable_um"][high & low_seg], right["cable_um"][~high & ~low_seg]),
    )

    # The multi-output share against comp and the segregation index, and its thresholds at each Rm.
    p["share"] = {
        "types": _rho(right["multi_output"], right["comp"]),
        "cells": rho_ci(brain, "multi_output", seg, controls=[brain["comp"]]),
        "cells_comp": _rho(brain["multi_output"], brain["comp"]),
    }
    # The random part of the sample: the random draws first, then one cell of each example type (samples.brain_cells).
    random_part = np.flatnonzero(brain["sample"] == "random")
    random_cells = random_part[:RANDOM_CELLS]
    assert set(brain["type"][random_part[RANDOM_CELLS:]]) <= set(EXAMPLES)
    # The size rule in parts of the sample: the random draws, the central brain, and each class of 30 cells or more.
    central = brain["super_class"] == "central"
    by_class = {
        c: _rho(
            brain["comp"][brain["super_class"] == c],
            brain["cable_um"][brain["super_class"] == c],
        )
        for c in classes
    }
    p["size_rule"] = {
        "random": _rho(brain["comp"][random_cells], brain["cable_um"][random_cells]),
        "central": (
            int(central.sum()),
            _rho(brain["comp"][central], brain["cable_um"][central]),
        ),
        "classes": (min(by_class.values()), max(by_class.values())),
        "lowest": min(by_class, key=by_class.get),
    }
    p["random"] = (
        len(random_cells),
        [int((brain[m][random_cells] >= ONE_OUTPUT).sum()) for _, m in rm_keys],
    )
    pool = np.array([tp in SEUNG_POOL for tp in right["type"]])
    candidate = np.array([tp in SEUNG_CANDIDATES for tp in right["type"]])
    p["seung"] = {
        name: (
            int(mask.sum()),
            [int((right[m][mask] < ONE_OUTPUT).sum()) for _, m in rm_keys],
        )
        for name, mask in (("pool", pool), ("candidate", candidate))
    }

    # Published physiology.
    p["units"] = _label_units(right)
    p["label_counts"] = {
        key: sum(len(v[2]) for v in p["units"].values() if key in v[:2])
        for key in ("voltage", "calcium")
    }
    p["physiology"] = _physiology_findings(context, f, p["units"])
    diameter = right["area_um2"] / right["cable_um"] / np.pi
    i = named["Dm13"]
    p["dm13"] = {
        "diameter": float(diameter[i]),
        "diameter_rank": int((diameter > diameter[i]).sum()) + 1,
    }
    # An analog of the Electrical Uniformity Index of Hao et al. from the mean voltage ratio A = 1 - loss.
    p["eui"] = {
        tp: float(
            2 * (1 - right["io_loss"][named[tp]]) / (2 - right["io_loss"][named[tp]])
        )
        for tp in ("Y3", "LMa1")
    }

    p["eui_arbors"] = {tp: _arbor_index(context, tp) for tp in ("Y3", "LMa1")}

    # Giant cells; deviation from the size rule against neurite thickness, also over all optic lobe types.
    p["large"] = _large_cell_findings(context, f)
    # Cable length, surface area and volume as predictors of κ, across the optic lobe types and the giant types.
    p["size_fit"] = {"ol": _size_fit(right), "giant": _size_fit(p["large"]["t"])}
    # The CT1-cell drawn in Figures 1 and 2 is the cell of the main sample.
    drawn = example_row(context, *EXAMPLE_CELLS[1][:2])
    assert np.isclose(
        context["tables"]["giant"]["cable_um"][drawn], right["cable_um"][named["CT1"]]
    )
    # The two example cells: their compartments, a current injection, and the loss from each input synapse.
    p["examples"] = {}
    for tp, side, _, _, _ in EXAMPLE_CELLS:
        row = example_row(context, tp, side)
        example = _example_electrics(example_cell(context, tp, side))
        # The same whole-skeleton measures as cached for the cell.
        for key in ("io_loss", "comp"):
            assert np.isclose(
                example[key], context["tables"]["giant"][key][row], atol=1e-6
            ), (tp, key)
        example[seg] = float(context["tables"]["giant"][seg][row])
        p["examples"][tp] = example
    ol = dict(right)
    ol["deviation"] = _deviation(right["comp"], right["cable_um"], f["l0"])
    ol["diameter_um"] = diameter
    p["ol_deviation_q"] = np.percentile(ol["deviation"], [25, 75])
    p["ol_diameter"] = rho_ci(ol, "deviation", "diameter_um", given_size=False)
    p["robust"] = _robustness_findings(context, f, p)
    p["network"] = _network_findings(context)
    # What reconnecting the broken branches changes: the compartmentalization of every FAFB cell of the samples
    # with the repair (as measured) and without it.
    with_repair = {
        int(rid): float(comp)
        for table in context["tables"].values()
        for rid, comp in zip(table["rid"], table["comp"])
    }
    without, errors = unrepaired(sorted(with_repair), context["version"])
    assert not errors, errors[:3]
    moved = np.array([abs(with_repair[rid] - without[rid]) for rid in with_repair])
    p["repair"] = {
        "cells": len(moved),
        "changed": int((moved > 1e-9).sum()),
        "over_001": int((moved > 0.01).sum()),
        "over_005": int((moved > 0.05).sum()),
    }
    p["seung_cells"] = seung_cells(context["version"])
    return p


def example_row(context, tp, side):
    # Row of an example cell in the table of the giant cells.
    giant = context["tables"]["giant"]
    return int(np.flatnonzero((giant["type"] == tp) & (giant["side"] == side))[0])


def example_cell(context, tp, side):
    """Skeleton and synapse positions of an example cell of a giant type (see cached_cell)."""
    rid = int(context["tables"]["giant"]["rid"][example_row(context, tp, side)])
    return cached_cell(context, rid)


def cached_cell(context, rid):
    """Skeleton (SWC rows, tree edges, root) and synapse positions (µm) of a cell, as the measures read them; cached
    on disk."""
    path = f"{CELL_CACHE}/{context['version']}/{rid}_{SKELETON}_skeleton.npz"
    if not os.path.exists(path):
        morphology, edges, root = skeletons.cell_skeleton(
            FAFB_DATASET, context["version"], rid, SKELETON
        )
        points = {
            direction: skeletons.synapse_points(
                skeletons.synapses_by_partner(
                    FAFB_DATASET, context["version"], rid, direction
                )
            )
            for direction in ("in", "out")
        }
        # The loader returns nothing on errors; do not cache that.
        assert len(points["in"]) and len(points["out"]), rid
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(
            path,
            morphology=morphology,
            edges=np.asarray(edges, dtype=np.int32),
            root=root,
            inputs=points["in"].astype(np.float32),
            outputs=points["out"].astype(np.float32),
        )
    with np.load(path) as data:
        cell = {key: data[key] for key in data.files}
    return {**cell, "nodes": cell["morphology"][:, 2:5], "root": int(cell["root"])}


def _example_electrics(cell):
    """What Figures 1 and 2 show of an example cell.

    On its whole skeleton (as in the Neuron Biophysics applet of Codex): the electrical compartments at the
    threshold of the paper, their number at other thresholds and membrane resistances, and the share of a steady
    voltage change at one input synapse that arrives at every node; and, as in the measures of the cells
    (measure_cell), the compartmentalization of the cell and the loss from every input synapse to the output
    synapses.
    """
    morphology, edges, root = cell["morphology"], cell["edges"].tolist(), cell["root"]
    count = len(morphology)
    nodes = [
        skeletons.nearest_nodes(cell[key].astype(float), cell["nodes"])
        for key in ("inputs", "outputs")
    ]
    n_in, n_out = (np.bincount(x, minlength=count) for x in nodes)
    edge_g, gleak, _ = model.passive_properties(morphology, cell["nodes"], edges, root)
    out = {"counts": {}}
    levels = (COMPARTMENT_THRESHOLD, *OTHER_THRESHOLDS)
    for factor in (1, *RM_FACTORS):
        shares = model.edge_shares(edges, edge_g, gleak / factor)
        cut, thresholds = model.compartment_cuts(edges, root, *shares, n_in, n_out)
        out["counts"][factor] = [1 + int((thresholds < t).sum()) for t in levels]
        if factor == 1:
            up, down = (x.tolist() for x in shares)
            # A node starts a piece where its edge is cut; a piece takes a color unlike the one it branches off.
            palette = len(COMPARTMENT_COLORS)
            label, colors, branches = np.zeros(count, dtype=int), [0], [0]
            for parent, child in edges:
                if cut[child] < COMPARTMENT_THRESHOLD:
                    above = label[parent]
                    label[child] = len(colors)
                    colors.append(
                        (colors[above] + 1 + branches[above] % (palette - 1)) % palette
                    )
                    branches[above] += 1
                    branches.append(0)
                else:
                    label[child] = label[parent]
            out["piece_color"] = np.asarray(colors)[label]
            # The mean share over the input-output synapse pairs of the whole cell.
            out["mean_share"] = float(thresholds[0]) if len(thresholds) else 1.0
    out["compartments"] = out["counts"][1][0]
    # Per node, the mean share of a voltage change there that arrives at the output synapses: the sum over the
    # outputs below a node, then over the rest of the cell through its parent.
    below = n_out.astype(float).tolist()
    for parent, child in reversed(edges):
        below[parent] += below[child] * down[child]
    reach = below[:]
    for parent, child in edges:
        reach[child] = (
            below[child] + (reach[parent] - below[child] * down[child]) * up[child]
        )
    reach = np.asarray(reach) / n_out.sum()
    # The injection site: an input synapse with the median share of the cell.
    ranked = nodes[0][np.argsort(reach[nodes[0]], kind="stable")]
    site = int(ranked[len(ranked) // 2])
    parents = np.full(count, -1)
    parents[[child for _, child in edges]] = [parent for parent, _ in edges]
    arrived = np.zeros(count)
    arrived[site] = 1
    path, node = {site}, site
    while parents[node] >= 0:
        arrived[parents[node]] = arrived[node] * up[node]
        node = int(parents[node])
        path.add(node)
    values = arrived.tolist()
    for parent, child in edges:
        if child not in path:
            values[child] = values[parent] * down[child]
    out["site"], out["arrived"] = site, np.asarray(values)
    # The share of the membrane that keeps at least the threshold share of the voltage at the injection site.
    out["lit"] = float(
        gleak[out["arrived"] >= COMPARTMENT_THRESHOLD].sum() / gleak.sum()
    )
    # The loss from every input synapse to the output synapses, and the compartmentalization of the cell.
    out["input_loss"] = 1 - reach[nodes[0]]
    out["io_loss"] = float(out["input_loss"].mean())
    out["comp"] = whole_skeleton_electrics(morphology, edges, root, None, None)["comp"]
    return out


def _source_keys(source):
    # Reference keys of a short citation string of literature.py ("Yang et al. 2016; Seung 2024a").
    return [
        first + year
        for first, year in re.findall(
            r"([A-ZÀ-Þ][\w\-]+)(?: et al\.| & [\w\-]+)? (\d{4}[a-z]?)", source
        )
    ]
