"""The cells of the study and their measures.

FAFB (FlyWire 783) unless stated. The samples: the cell types intrinsic to each optic lobe (up to 5 cells per type),
a whole-brain sample (810 cells), every cell of the classic large visual types (the giant cells of the paper),
projection neurons with published voltage imaging (controls), and the male optic lobe (up to 3 cells per
type). The measures of a cell are computed once and kept in results/, one line per cell.

    context = samples.context()
"""

import collections
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from c18n import skeletons
from c18n.data import FAFB_DATASET, MAOL_DATASET, RESULTS, VERSIONS, neurons, type_names
from c18n.measures import (
    SEUNG_CELLS,
    SEUNG_RM_FACTORS,
    SKELETON,
    compartments_cell,
    measure_cell,
    robustness_cell,
    tree_arrays,
    whole_skeleton_electrics,
)

MIN_SYNAPSES = 50
OL_CELLS_PER_TYPE = 5
SIZE_BINS = 6
# Male optic lobe: cells per type.
MAOL_CELLS = 3
WORKERS = 8
# Projection neurons with voltage imaging in Hao et al. (2026): uniform (pooling) LC4, LC11, LPLC2; nonuniform LC14b.
CONTROL_TYPES = ("LC4", "LC11", "LPLC2", "LC14b")
# The whole-brain sample: one cell of each example type is always included.
EXAMPLES = ["CT1", "Am1", "LMa3", "DCH", "VCH", "H2", "VS1", "HSE", "Mi1", "T4a"]
# Classic large visual neurons (FAFB names): giant amacrine-like interneurons and lobula plate tangential cells.
GIANT_TYPES = {
    "amacrine-like": [
        "CT1",
        "Am1",
        "LPi15",
        "LPi14",
        "LPi12",
        "LPi13",
        "Li30",
        "Li31",
        "Li32",
        "Li33",
        "Sm40",
        "Sm41",
        "Sm42",
        "Pm13",
        "Pm14",
    ],
    "tangential": [
        "HSE",
        "HSN",
        "HSS",
        "LPT04_HST",
        "VS1",
        "VS2",
        "VS3",
        "VS4",
        "VS5",
        "VS6",
        "VS7",
        "VS8",
        "DCH",
        "VCH",
        "H1",
        "H2",
    ],
}
# Columns of a cell table that have a type median.
_NUMERIC = [
    "comp",
    "comp_rm025",
    "comp_rm4",
    "io_loss",
    "io_loss_shuffled",
    "io_loss_uniform",
    "io_excess",
    "multi_output",
    "multi_output_rm025",
    "multi_output_rm4",
    "signals",
    "segregation",
    "mixing_2",
    "mixing_50",
    "mixing_length_um",
    "mincut_rel",
    "emd_um",
    "radius_um",
    "flow_segregation",
    "cable_um",
    "n_in",
    "n_out",
]


# ---------- results ----------


def _call(job):
    # One cell in a worker process; a failure is returned, not kept.
    function, rid, args = job
    try:
        return function(rid, *args)
    except Exception as e:
        return {"rid": rid, "error": f"{type(e).__name__}: {e}"[:300]}


def kept(name, function, rids, *args):
    """function(rid, *args) of every cell, by cell ID, and the failures.

    Read from results/<name>.jsonl where a cell was computed before (one line per cell); the others are computed
    in worker processes and added to the file. A cell that fails is computed again on the next run.
    """
    path = f"{RESULTS}/{name}.jsonl"
    done = {}
    if os.path.exists(path):
        with open(path) as file:
            for line in file:
                result = json.loads(line)
                done[result["rid"]] = result
    rids = [int(rid) for rid in rids]
    missing = [rid for rid in dict.fromkeys(rids) if rid not in done]
    errors = []
    if missing:
        print(f"{name}: {len(missing)} cells to compute", flush=True)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Workers inherit the environment: two math threads each, so the pool does not oversubscribe the cores.
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS",
        ):
            os.environ.setdefault(var, "2")
        jobs = [(function, rid, args) for rid in missing]
        with ProcessPoolExecutor(WORKERS) as pool, open(path, "a") as file:
            for result in pool.map(_call, jobs):
                if "error" in result:
                    errors.append(result)
                else:
                    done[result["rid"]] = result
                    file.write(json.dumps(result) + "\n")
                    file.flush()
    return {rid: done[rid] for rid in rids if rid in done}, errors


def measured(cells, version):
    """The measures of cells (measures.measure_cell) with the fields of their sample, as column arrays, and the
    cells that could not be measured."""
    results, errors = kept(
        f"fafb_{version}/measures", measure_cell, [c["rid"] for c in cells], version
    )
    rows = [{**c, **results[c["rid"]]} for c in cells if c["rid"] in results]
    if not rows:
        raise RuntimeError(f"No cell could be measured: {errors[0]['error']}")
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}, errors


def robustness(rids, version):
    """The electrical measures under other assumptions (measures.robustness_cell), by cell ID, and the failures."""
    return kept(f"fafb_{version}/robustness", robustness_cell, rids, version)


def compartments(rids, version, skeleton=SKELETON):
    """Numbers of electrical compartments (measures.compartments_cell) by cell ID, and the failures."""
    name = "compartments" if skeleton == SKELETON else "compartments_unrepaired"
    results, errors = kept(
        f"fafb_{version}/{name}", compartments_cell, rids, version, skeleton
    )
    return {rid: r["compartments"] for rid, r in results.items()}, errors


def _unrepaired_comp(rid, version):
    morphology, edges, root = skeletons.cell_skeleton(
        FAFB_DATASET, version, rid, skeletons.UNREPAIRED_SKELETON
    )
    comp = whole_skeleton_electrics(morphology, edges, root, None, None)["comp"]
    return {"rid": rid, "comp": float(comp)}


def unrepaired(rids, version):
    """Compartmentalization on the skeletons without the repair of their broken branches, by cell ID, and the
    failures."""
    results, errors = kept(
        f"fafb_{version}/comp_unrepaired", _unrepaired_comp, rids, version
    )
    return {rid: r["comp"] for rid, r in results.items()}, errors


def seung_cells(version):
    """The rank-one error of Seung (2025) and the multi-output share of his three cells, at the default membrane
    resistance and at his two parameter sets: {type: {factor: {rank_one_error, multi_output, comp}}}.
    """
    path = f"{RESULTS}/fafb_{version}/seung.json"
    if not os.path.exists(path):
        result = {}
        for tp, rid in SEUNG_CELLS:
            morphology, edges, root = skeletons.cell_skeleton(
                FAFB_DATASET, version, rid, SKELETON
            )
            counts = [
                np.bincount(nodes, minlength=len(morphology)).astype(float)
                for nodes in skeletons.synapse_nodes(
                    FAFB_DATASET, version, rid, morphology[:, 2:5]
                )
            ]
            result[tp] = {}
            for factor in (1.0,) + SEUNG_RM_FACTORS:
                e = whole_skeleton_electrics(
                    morphology, edges, root, *counts, factor, rank_one=True
                )
                result[tp][str(factor)] = {
                    k: e[k] for k in ("rank_one_error", "multi_output", "comp")
                }
        with open(path, "w") as file:
            json.dump(result, file, indent=1)
    with open(path) as file:
        return json.load(file)


# ---------- samples ----------


def _enough_synapses(n):
    return n["input_synapses"] >= MIN_SYNAPSES and n["output_synapses"] >= MIN_SYNAPSES


def ol_cells(side):
    """Optic lobe intrinsic cells of one side: up to 5 per type (seed 0) with >= 50 inputs and outputs.

    Typed cells intrinsic to that optic lobe (a few giant cells such as CT1 have their soma on the other side),
    photoreceptors (super class sensory) excluded. "type_cells" is the number of cells of the type on that side,
    before the synapse filter, and "type_synapses" their synapses.
    """
    nd = neurons(FAFB_DATASET)
    by_type = collections.defaultdict(list)
    for rid, n in nd.items():
        if n["ol_intrinsic"] == side and n["type"] and n["super_class"] != "sensory":
            by_type[n["type"]].append(rid)
    cells = []
    for tp in sorted(by_type):
        eligible = sorted(r for r in by_type[tp] if _enough_synapses(nd[r]))
        picked = random.Random(0).sample(
            eligible, min(OL_CELLS_PER_TYPE, len(eligible))
        )
        cells += [
            {
                "rid": rid,
                "type": tp,
                "type_cells": len(by_type[tp]),
                "type_synapses": sum(
                    nd[r]["input_synapses"] + nd[r]["output_synapses"]
                    for r in by_type[tp]
                ),
                "type_eligible": len(eligible),
                "side": side,
            }
            for rid in sorted(picked)
        ]
    return cells


def control_cells(types=CONTROL_TYPES):
    """Up to 5 right-side cells (seed 0) of each projection neuron type imaged by Hao et al. (2026)."""
    nd = neurons(FAFB_DATASET)
    cells = []
    for tp in types:
        rids = sorted(
            r
            for r, n in nd.items()
            if n["type"] == tp and n["side"] == "right" and _enough_synapses(n)
        )
        picked = random.Random(0).sample(rids, min(OL_CELLS_PER_TYPE, len(rids)))
        cells += [{"rid": rid, "type": tp} for rid in sorted(picked)]
    return cells


def brain_cells():
    """The 810 cells of the whole-brain sample: 210 random (with examples) and 600 stratified by cable length.

    Random: 200 cells drawn with seed 0 from cells with >= 50 inputs and >= 50 outputs, plus one cell of each
    example type. Stratified: 6 equal-width bins of log cable length (edges at the 0.5 / 99.5 percentiles of
    eligible cells), 100 per bin, round-robin over super classes, at most 3 cells per type (counting the random
    ones).
    """
    nd = neurons(FAFB_DATASET)
    candidates = sorted(r for r, n in nd.items() if _enough_synapses(n))
    first = random.Random(0).sample(candidates, 200)
    for tp in EXAMPLES:
        rid = next((r for r in candidates if nd[r]["type"] == tp), None)
        if rid and rid not in first:
            first.append(rid)

    eligible = [r for r in candidates if nd[r]["length_nm"] > 0]
    log_length = {r: np.log10(nd[r]["length_nm"] / 1000) for r in eligible}
    edges = np.linspace(
        *np.percentile(list(log_length.values()), [0.5, 99.5]), SIZE_BINS + 1
    )

    def size_bin(rid):
        position = np.searchsorted(
            edges, np.log10(nd[rid]["length_nm"] / 1000), "right"
        )
        return int(np.clip(position - 1, 0, SIZE_BINS - 1))

    def type_key(rid):
        return nd[rid]["type"] or f"untyped_{rid}"

    rng = random.Random(0)
    per_type = collections.Counter(type_key(r) for r in first if r in log_length)
    by_bin = collections.defaultdict(list)
    for rid in eligible:
        if rid not in set(first) and edges[0] <= log_length[rid] <= edges[-1]:
            by_bin[size_bin(rid)].append(rid)
    second = []
    for b in range(SIZE_BINS):
        by_class = collections.defaultdict(list)
        for rid in by_bin[b]:
            by_class[nd[rid]["super_class"] or "unknown"].append(rid)
        for rids in by_class.values():
            rng.shuffle(rids)
        classes = sorted(by_class)
        rng.shuffle(classes)
        picked = []
        while len(picked) < 100 and any(by_class.values()):
            for sc in classes:
                while by_class[sc]:
                    rid = by_class[sc].pop()
                    if per_type[type_key(rid)] < 3:
                        per_type[type_key(rid)] += 1
                        picked.append(rid)
                        break
                if len(picked) >= 100:
                    break
        second += picked

    return [
        {
            "rid": rid,
            "sample": sample,
            "bin": size_bin(rid),
            "type": nd[rid]["type"] or "untyped",
            "super_class": nd[rid]["super_class"] or "unknown",
        }
        for sample, rids in (("random", first), ("stratified", second))
        for rid in rids
    ]


def giant_cells():
    """Every cell of the classic large visual types (GIANT_TYPES), both sides."""
    nd = neurons(FAFB_DATASET)
    return [
        {"rid": rid, "type": tp, "group": group, "side": nd[rid]["side"]}
        for group, types in GIANT_TYPES.items()
        for tp in types
        for rid in sorted(r for r, n in nd.items() if n["type"] == tp)
    ]


def _maol_comp(rid, version):
    # comp and cable length (µm) of one male optic lobe cell.
    morphology, edges, root = skeletons.cell_skeleton(
        MAOL_DATASET, version, rid, SKELETON
    )
    return {
        "rid": rid,
        "comp": whole_skeleton_electrics(morphology, edges, root, None, None)["comp"],
        "cable_um": float(tree_arrays(morphology, edges)[1].sum()),
    }


def maol_comp(fafb_types):
    """comp of the male optic lobe types that correspond to FAFB types: up to 3 cells per type (seed 0, >= 50
    input and output synapses by the counts of the male optic lobe). Returns {FAFB type: (median comp, median
    cable µm, Janelia names, mapping flag)}; flag is "", "collision" or "multiple"; unmapped types are left out.
    """
    version = VERSIONS[MAOL_DATASET]
    by_type = collections.defaultdict(list)
    for rid, n in neurons(MAOL_DATASET).items():
        if _enough_synapses(n):
            by_type[n["type"]].append(rid)
    plan = {}
    for tp in fafb_types:
        names, flag = janelia_names([tp])[tp]
        if flag == "no mapping":
            continue
        rids = sorted(r for name in names.split("/") for r in by_type.get(name, []))
        if rids:
            plan[tp] = (
                random.Random(0).sample(rids, min(MAOL_CELLS, len(rids))),
                tuple(names.split("/")),
                flag,
            )
    cells, _ = kept(
        f"maol_{version}/comp",
        _maol_comp,
        [rid for rids, _, _ in plan.values() for rid in rids],
        version,
    )
    return {
        tp: (
            float(np.median([cells[r]["comp"] for r in rids])),
            float(np.median([cells[r]["cable_um"] for r in rids])),
            names,
            flag,
        )
        for tp, (rids, names, flag) in plan.items()
    }


# ---------- tables ----------


def janelia_names(types):
    """FAFB type -> (Janelia names joined by "/", flag); flag: "", "collision", "multiple" or "no mapping"."""
    names = {}
    for tp in types:
        info = type_names().get(tp)
        if not info:
            names[tp] = ("", "no mapping")
        else:
            flag = (
                "multiple"
                if info["multiple"]
                else "collision" if info["collision"] else ""
            )
            names[tp] = ("/".join(info["targets"]), flag)
    return names


def by_type(d):
    """Type medians of a cell table: {"type": names, column: values}, plus the number of measured cells."""
    types = sorted(set(d["type"]))
    index = {t: np.flatnonzero(d["type"] == t) for t in types}
    out = {
        "type": np.array(types),
        "measured": np.array([len(index[t]) for t in types]),
    }
    extras = (
        "type_cells",
        "type_eligible",
        "area_um2",
        "volume_um3",
        "caliber",
        "comp_beyond_area",
    )
    for key in _NUMERIC + [k for k in extras if k in d]:
        values = np.asarray(d[key], float)
        out[key] = np.array([np.median(values[index[t]]) for t in types])
    return out


def _with_derived(d):
    # The loss beyond its null, and the measures at the two other membrane resistances as columns.
    d = dict(d)
    d["io_excess"] = d["io_loss"] - d["io_loss_shuffled"]
    d["comp_rm025"], d["comp_rm4"] = np.asarray(d.pop("comp_rm"), float).T
    d["multi_output_rm025"], d["multi_output_rm4"] = np.asarray(
        d.pop("multi_output_rm"), float
    ).T
    return d


def _area_um2(rids):
    # Membrane surface area of the cells (µm²).
    nd = neurons(FAFB_DATASET)
    return np.array([nd[r]["area_nm"] / 1e6 for r in rids])


def _volume_um3(rids):
    # Volume of the cells (µm³).
    nd = neurons(FAFB_DATASET)
    return np.array([nd[r]["volume_nm"] / 1e9 for r in rids])


def context():
    """Everything the statistics and figures take from data: cell tables, type medians, replications."""
    version = VERSIONS[FAFB_DATASET]
    tables, errors = {}, {}
    for side in ("right", "left"):
        d, errors[side] = measured(ol_cells(side), version)
        tables[side] = _with_derived(d)
        tables[side]["area_um2"] = _area_um2(d["rid"])
        tables[side]["volume_um3"] = _volume_um3(d["rid"])
    d, errors["brain"] = measured(brain_cells(), version)
    tables["brain"] = _with_derived(d)
    controls, errors["controls"] = measured(control_cells(), version)
    d, errors["giant"] = measured(giant_cells(), version)
    d = _with_derived(d)
    # Membrane area, volume, caliber (membrane per µm of cable) and comp beyond membrane area of the giant cells.
    d["area_um2"] = _area_um2(d["rid"])
    d["volume_um3"] = _volume_um3(d["rid"])
    d["caliber"] = d["area_um2"] / d["cable_um"]
    logit, log_area = np.log(d["comp"] / (1 - d["comp"])), np.log(d["area_um2"])
    d["comp_beyond_area"] = logit - np.polyval(np.polyfit(log_area, logit, 1), log_area)
    tables["giant"] = d
    types = {side: by_type(tables[side]) for side in ("right", "left")}
    return {
        "version": version,
        "tables": tables,
        "types": types,
        "errors": errors,
        "controls": by_type(_with_derived(controls)),
        "maol": maol_comp(list(types["right"]["type"])),
    }
