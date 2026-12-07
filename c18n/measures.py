"""The measures of a cell.

Electrical, from the passive model on the whole skeleton: compartmentalization ("comp", κ in the paper), the
input-output voltage loss ("io_loss", Λ) with its nulls, and the multi-output share. Anatomical, from the positions
of the input and output synapses on the skeleton: the segregation index, the relative minimum cut, the mixing index
and the mixing length. measure_cell computes them for one FAFB cell.
"""

import numpy as np
from scipy.stats import wasserstein_distance

from c18n import model, skeletons
from c18n.data import FAFB_DATASET

# Membrane resistance factors for the sensitivity check (the leak scales with 1 / factor).
RM_FACTORS = (0.25, 4)
# The skeleton that all measures use: the one made from the cell's mesh, with its broken branches reconnected.
SKELETON = "repaired"
# Mixing length: the scale at which the mixing index reaches this level; larger cells sampled to this many synapses.
MIXING_LEVEL = 0.8
MAX_PAIR_SYNAPSES = 2000
# Multi-output share: the largest eigenvalues taken exactly, and the random probes that estimate the rest of
# the spectrum for the effective number of signals; smaller problems are solved densely.
SIGNAL_EIGENVALUES = 6
SIGNAL_PROBES = 32
SIGNAL_DENSE = 200


def tree_arrays(morphology, edges):
    # Parent of each skeleton node (-1 at the root), segment length to it (µm), and parents-first order.
    coords = morphology[:, 2:5]
    pairs = np.asarray(edges).reshape(-1, 2)
    parent = np.full(len(coords), -1)
    parent[pairs[:, 1]] = pairs[:, 0]
    length = np.zeros(len(coords))
    length[pairs[:, 1]] = np.linalg.norm(
        coords[pairs[:, 1]] - coords[pairs[:, 0]], axis=1
    )
    children = [[] for _ in range(len(parent))]
    for node, up in enumerate(parent):
        if up >= 0:
            children[up].append(node)
    order = [int(np.flatnonzero(parent < 0)[0])]
    for node in order:
        order.extend(children[node])
    return parent, length, np.asarray(order)


def min_cuts(parent, order, n_in, n_out):
    """Fewest skeleton edges to cut so every piece holds only inputs, only outputs, or no synapses.

    Synapses are leaves on their nearest node (a node with both kinds needs its leaves cut). Exact tree
    dynamic program: cost[v, s] is the fewest cuts in v's subtree when v's piece is empty (0), input-only
    (1) or output-only (2).
    """
    cost = np.zeros((len(parent), 3), np.int64)
    cost[:, 0] = n_in + n_out
    cost[:, 1] = n_out
    cost[:, 2] = n_in
    for node in order[::-1]:
        up = parent[node]
        if up >= 0:
            child = cost[node]
            cut = 1 + child.min()
            cost[up, 0] += min(cut, child[0])
            cost[up, 1] += min(cut, child[0], child[1])
            cost[up, 2] += min(cut, child[0], child[2])
    return int(cost[order[0]].min())


def tree_emd(parent, order, length, n_in, n_out):
    # Earth mover's distance along the tree between the input and output synapse distributions (µm).
    flow = n_in / n_in.sum() - n_out / n_out.sum()
    for node in order[::-1]:
        if parent[node] >= 0:
            flow[parent[node]] += flow[node]
    return float((length * np.abs(flow)).sum())


class TreeDistances:
    """Path distances between nodes of a tree (binary lifting for lowest common ancestors)."""

    def __init__(self, parent, length, order):
        node_count = len(parent)
        self.depth = np.zeros(node_count, dtype=np.int64)
        self.distance_from_root = np.zeros(node_count)
        for node in order[1:]:
            self.depth[node] = self.depth[parent[node]] + 1
            self.distance_from_root[node] = (
                self.distance_from_root[parent[node]] + length[node]
            )
        # ancestors[k][n] is n's ancestor 2^k levels up (the root maps to itself).
        self.ancestors = [np.where(parent < 0, np.arange(node_count), parent)]
        while (1 << len(self.ancestors)) <= self.depth.max():
            self.ancestors.append(self.ancestors[-1][self.ancestors[-1]])

    def distance(self, a, b):
        a, b = np.array(a, dtype=np.int64), np.array(b, dtype=np.int64)
        da, db_ = self.distance_from_root[a], self.distance_from_root[b]
        swap = self.depth[a] < self.depth[b]
        a[swap], b[swap] = b[swap], a[swap].copy()
        gap = self.depth[a] - self.depth[b]
        for k, up in enumerate(self.ancestors):
            lift = ((gap >> k) & 1).astype(bool)
            a[lift] = up[a[lift]]
        for up in reversed(self.ancestors):
            differ = up[a] != up[b]
            a[differ], b[differ] = up[a[differ]], up[b[differ]]
        meet = np.where(a == b, a, self.ancestors[0][a])
        return da + db_ - 2 * self.distance_from_root[meet]


def sampled_pairs(tree, input_nodes, output_nodes, rng, max_synapses):
    # Path distances between all pairs of synapses (larger cells sampled to max_synapses, keeping the
    # input/output ratio); returns the pair indices, distances and which synapses are outputs.
    total = len(input_nodes) + len(output_nodes)
    if total > max_synapses:
        keep = max(1, round(max_synapses * len(input_nodes) / total))
        input_nodes = rng.choice(input_nodes, keep, replace=False)
        output_nodes = rng.choice(
            output_nodes, max(1, max_synapses - keep), replace=False
        )
    nodes = np.concatenate([input_nodes, output_nodes])
    is_output = np.arange(len(nodes)) >= len(input_nodes)
    first, second = np.triu_indices(len(nodes), k=1)
    return first, second, tree.distance(nodes[first], nodes[second]), is_output


def segregation_index(pairs, rng, shuffles=10):
    """Input/output segregation along the skeleton against a label-shuffle null.

    Per pair kind (input-input, output-output, input-output): the Wasserstein distance between observed
    path distances and those after shuffling which synapses are inputs, signed + when observed pairs are
    farther apart, in units of the mean pair distance. Index = shift(io) - mean(shift(ii), shift(oo)):
    about 0 when intermingled, higher when segregated. pairs: from sampled_pairs.
    """
    first, second, distances, is_output = pairs

    def split(labels):
        kind = labels[first].astype(int) + labels[second]
        return [distances[kind == k] for k in (0, 2, 1)]

    observed = split(is_output)
    shuffled = [split(rng.permutation(is_output)) for _ in range(shuffles)]
    scale = distances.mean() or 1.0
    shifts = []
    for k, values in enumerate(observed):
        pooled = np.concatenate([s[k] for s in shuffled])
        sign = np.sign(values.mean() - pooled.mean())
        shifts.append(float(sign * wasserstein_distance(values, pooled) / scale))
    return shifts[2] - (shifts[0] + shifts[1]) / 2


def mixing_index(pairs, scales_um):
    """Input/output mixing by scale: among synapse pairs less than s µm apart along the skeleton, the share
    of input-output pairs relative to that share among all pairs (what shuffled labels give). 1 = mixed
    like shuffled labels, 0 = no input within s of an output; NaN with fewer than 20 pairs that close.
    """
    first, second, distances, is_output = pairs
    mixed = is_output[first] != is_output[second]
    order = np.argsort(distances)
    within = np.searchsorted(distances[order], scales_um, "left")
    share = np.concatenate([[0], np.cumsum(mixed[order])])[within] / np.maximum(
        within, 1
    )
    return np.where(within >= 20, share / mixed.mean(), np.nan)


def mixing_length(pairs, level=MIXING_LEVEL):
    # Smallest scale (µm, from 1 µm, 20 steps per decade) at which the mixing index reaches the level.
    grid = np.logspace(0, 3, 61)
    reached = np.flatnonzero(mixing_index(pairs, grid) >= level)
    # Never reached: censored at the largest scale (1 mm), so the most segregated cells are kept.
    return float(grid[reached[0]] if len(reached) else grid[-1])


def _tree_electrics(edges, edge_g, gleak):
    """Input resistance R_jj of every node of a passive tree, and the squared coupling across the edge of every
    node to its parent, R_pc² / (R_pp R_cc), from two passes over the tree (as model.edge_shares).
    """
    count = len(gleak)
    g = np.asarray(edge_g, dtype=float).tolist()
    # Conductance to ground of each node's subtree seen at the node, and seen through its edge.
    below = np.asarray(gleak, dtype=float).tolist()
    branch = [0.0] * count
    for p, c in reversed(edges):
        branch[c] = g[c] * below[c] / (g[c] + below[c])
        below[p] += branch[c]
    # Conductance of the rest of the cell seen at each node's parent, and through the node's own edge.
    rest, above = [0.0] * count, [0.0] * count
    squared = [1.0] * count
    for p, c in edges:
        rest[c] = below[p] - branch[c] + above[p]
        above[c] = g[c] * rest[c] / (g[c] + rest[c])
        # Shares of a voltage change crossing the edge: up g / (g + rest), down g / (g + below).
        squared[c] = g[c] / (g[c] + rest[c]) * g[c] / (g[c] + below[c])
    resistance = 1 / (np.asarray(below) + np.asarray(above))
    return resistance, np.asarray(squared)


def _tree_spread(edges, weight, x):
    """P(x)_k = sum over all nodes j of W(j, k) x_j, where W(j, k) is the product of the weights of the edges on
    the path between j and k (each edge named by its child node; W(k, k) = 1): one pass up the tree and one down.
    The sum over all pairs, sum_jk x_j y_k W(j, k), is y @ P(x).
    """
    w = np.asarray(weight, dtype=float).tolist()
    # From the node's own subtree.
    below = np.asarray(x, dtype=float).tolist()
    for p, c in reversed(edges):
        below[p] += below[c] * w[c]
    spread = below[:]
    for p, c in edges:
        spread[c] = below[c] + (spread[p] - below[c] * w[c]) * w[c]
    return np.asarray(spread)


def _top_spectrum(apply, size, total):
    """Largest eigenvalue and sum of squared eigenvalues of a symmetric positive operator of a given trace
    (total). Small operators densely; larger ones by Lanczos for the largest eigenvalues and random probes
    (fixed seed) for the squares of the rest, which matter only when many eigenvalues are of similar size.
    """
    from scipy.sparse.linalg import LinearOperator, eigsh

    if size <= SIGNAL_DENSE:
        dense = np.column_stack([apply(column) for column in np.eye(size)])
        values = np.linalg.eigvalsh((dense + dense.T) / 2)
        return float(values[-1]), float((dense * dense).sum())
    values, vectors = eigsh(
        LinearOperator((size, size), matvec=apply, dtype=float),
        k=SIGNAL_EIGENVALUES,
        which="LA",
    )
    rng = np.random.default_rng(0)
    rest = []
    for _ in range(SIGNAL_PROBES):
        probe = rng.choice([-1.0, 1.0], size)
        image = apply(probe) - vectors @ (values * (vectors.T @ probe))
        rest.append(image @ image)
    return float(values.max()), float((values**2).sum() + np.mean(rest))


def whole_skeleton_electrics(
    morphology, edges, root, n_in, n_out, rm_factor=1.0, load=None, rank_one=False
):
    """The electrical measures of a cell on its whole skeleton, at rm_factor times the default membrane
    resistance, as the Neuron Biophysics applet of Codex defines them but without the transfer resistance
    matrix: comp, io_loss, io_loss_shuffled, io_loss_uniform, and

    multi_output: share of the input->output coupling that one signal cannot carry. B = coupling between output
    and input nodes, weighted by the square roots of their synapse counts. 1 - (largest squared singular value /
    sum of squares): 0 when the cell is isopotential or one point separates all inputs from all outputs (then B
    has rank one), whatever the compartmentalization (after Seung 2025).
    signals: effective number of signals, the participation ratio of the squared singular values.

    The conductance matrix of the tree is factorized once; its solves give R x for any x, and with the input
    resistances R_jj the coupling C = R / sqrt(R_jj R_kk) and the shares R_jk / R_jj. Only the sum of squared
    couplings needs the tree itself: C_jk² is the product of the squared couplings of the edges between j and k.
    n_in, n_out: input and output synapses per skeleton node (None: comp only).
    load: extra conductance per node (S), e.g. of open synaptic channels; comp stays weighted by membrane area,
    and io_loss_uniform is not defined with a load.
    rank_one: also rank_one_error, the criterion of Seung (2025) on the transfer resistances themselves: one minus
    the share of the largest squared singular value of R between output and input synapses (dense; small cells).
    """
    import scipy.sparse as sparse
    from scipy.sparse.linalg import factorized

    edge_g, gleak, _ = model.passive_properties(
        morphology, morphology[:, 2:5], edges, root
    )
    leak = gleak / rm_factor
    shunt = leak if load is None else leak + load
    count = len(leak)
    pairs = np.asarray(edges, dtype=int).reshape(-1, 2)
    up, down = pairs[:, 0], pairs[:, 1]
    diagonal = shunt.astype(float).copy()
    np.add.at(diagonal, up, edge_g[down])
    np.add.at(diagonal, down, edge_g[down])
    nodes = np.arange(count)
    solve = factorized(
        sparse.csc_matrix(
            (
                np.concatenate([diagonal, -edge_g[down], -edge_g[down]]),
                (np.concatenate([nodes, up, down]), np.concatenate([nodes, down, up])),
            ),
            shape=(count, count),
        )
    )
    resistance, squared = _tree_electrics(edges, edge_g, shunt)
    scale = 1 / np.sqrt(resistance)

    def coupled(x):
        # C x.
        return scale * solve(scale * x)

    # comp: one minus the coupling to the rest of the cell, weighted by membrane area (leak) on both sides.
    area = leak.sum()
    isolation = (
        1 - (coupled(leak) - leak) / (area - leak) if count > 1 else np.zeros(count)
    )
    out = {"comp": float(isolation @ leak / area)}
    if n_in is None:
        return out
    w_in, w_out = np.asarray(n_in, dtype=float), np.asarray(n_out, dtype=float)
    # Shares R_jk / R_jj of the voltage at an input synapse arriving at the output synapses.
    out["io_loss"] = float(
        1 - (w_in / resistance) @ solve(w_out) / (w_in.sum() * w_out.sum())
    )
    # Null: the exact mean over all relabelings of the same synapse sites as inputs or outputs (counts kept).
    w_all = w_in + w_out
    total = w_all.sum()
    pooled = float((w_all / resistance) @ solve(w_all)) / total**2
    out["io_loss_shuffled"] = float(1 - (total * pooled - 1) / (total - 1))
    # With inputs and outputs spread uniformly over the membrane: 1 - mean fraction of the membrane
    # conductance seen from a site (R g = 1, so no transfer resistance is involved).
    out["io_loss_uniform"] = float(1 - (leak / area) @ (1 / (area * resistance)))
    # Multi-output share: B = sqrt(outputs) C sqrt(inputs); its squared singular values are the eigenvalues of
    # B B' or B' B, whichever is smaller.
    sides = sorted(
        ((np.flatnonzero(w_out), w_out), (np.flatnonzero(w_in), w_in)),
        key=lambda side: len(side[0]),
    )
    (near, near_weight), (far, far_weight) = sides
    root_weight = np.sqrt(near_weight[near])

    def gram(vector):
        x = np.zeros(count)
        x[near] = root_weight * vector
        y = np.zeros(count)
        y[far] = far_weight[far] * coupled(x)[far]
        return root_weight * coupled(y)[near]

    frobenius = float(w_out @ _tree_spread(edges, squared, w_in))
    top, squares = _top_spectrum(gram, len(near), frobenius)
    out["multi_output"] = 1 - top / frobenius
    out["signals"] = frobenius**2 / squares
    if rank_one:
        outputs, inputs = np.flatnonzero(w_out), np.flatnonzero(w_in)
        transfer = np.empty((len(outputs), len(inputs)))
        for column, node in enumerate(inputs):
            unit = np.zeros(count)
            unit[node] = 1.0
            transfer[:, column] = solve(unit)[outputs]
        # One row per output synapse and one column per input synapse.
        values = np.linalg.svd(
            np.sqrt(w_out[outputs])[:, None] * transfer * np.sqrt(w_in[inputs]),
            compute_uv=False,
        )
        out["rank_one_error"] = float(1 - values[0] ** 2 / (values**2).sum())
    return out


def flow_segregation(parent, order, n_in, n_out):
    """Segregation index of Schneider-Mizell et al. (2016): split the arbor at the edge with the highest
    synapse flow centrality (input-output paths through it), then 1 - (synapse-weighted entropy of the
    output fraction in the two parts) / (entropy of the whole cell). 0 = no axon-dendrite split (amacrine-like),
    1 = inputs and outputs fully separated.
    """
    below_in, below_out = n_in.astype(float).copy(), n_out.astype(float).copy()
    for node in order[::-1]:
        if parent[node] >= 0:
            below_in[parent[node]] += below_in[node]
            below_out[parent[node]] += below_out[node]
    total_in, total_out = below_in[order[0]], below_out[order[0]]
    flow = below_in * (total_out - below_out) + below_out * (total_in - below_in)
    flow[order[0]] = -1
    split = int(np.argmax(flow))

    def entropy(n_input, n_output):
        p = n_output / (n_input + n_output)
        return 0.0 if p in (0, 1) else float(-p * np.log(p) - (1 - p) * np.log(1 - p))

    parts = [
        (below_in[split], below_out[split]),
        (total_in - below_in[split], total_out - below_out[split]),
    ]
    whole = entropy(total_in, total_out)
    mixed = sum((a + b) * entropy(a, b) for a, b in parts if a + b) / (
        total_in + total_out
    )
    return 1 - mixed / whole if whole else 0.0


def measure_cell(rid, version):
    """Electrical and anatomical measures of one FAFB cell (synapse positions as in Codex)."""
    morphology, edges, root = skeletons.cell_skeleton(
        FAFB_DATASET, version, rid, SKELETON
    )
    coords = morphology[:, 2:5]
    parent, length, order = tree_arrays(morphology, edges)
    nodes = dict(
        zip(("in", "out"), skeletons.synapse_nodes(FAFB_DATASET, version, rid, coords))
    )
    n_in, n_out = (
        np.bincount(nodes[d], minlength=len(parent)).astype(float)
        for d in ("in", "out")
    )

    cuts = min_cuts(parent, order, n_in, n_out)
    electrics = whole_skeleton_electrics(morphology, edges, root, n_in, n_out)
    scaled = [
        whole_skeleton_electrics(morphology, edges, root, n_in, n_out, factor)
        for factor in RM_FACTORS
    ]
    rng = np.random.default_rng(0)
    pairs = sampled_pairs(
        TreeDistances(parent, length, order),
        nodes["in"],
        nodes["out"],
        rng,
        MAX_PAIR_SYNAPSES,
    )
    return {
        "rid": rid,
        "comp": electrics["comp"],
        "comp_rm": [e["comp"] for e in scaled],
        "io_loss": electrics["io_loss"],
        "io_loss_shuffled": electrics["io_loss_shuffled"],
        "io_loss_uniform": electrics["io_loss_uniform"],
        "multi_output": electrics["multi_output"],
        "multi_output_rm": [e["multi_output"] for e in scaled],
        "signals": electrics["signals"],
        "emd_um": tree_emd(parent, order, length, n_in, n_out),
        "cuts": cuts,
        "mincut_rel": cuts / min(n_in.sum(), n_out.sum()),
        "segregation": segregation_index(pairs, rng),
        "flow_segregation": flow_segregation(parent, order, n_in, n_out),
        "mixing_2": float(mixing_index(pairs, [2.0])[0]),
        "mixing_50": float(mixing_index(pairs, [50.0])[0]),
        "mixing_length_um": mixing_length(pairs),
        "cable_um": float(length.sum()),
        # Median neurite radius (µm) of the skeleton nodes with a radius.
        "radius_um": float(np.median(morphology[morphology[:, 5] > 0, 5])),
        "n_in": int(n_in.sum()),
        "n_out": int(n_out.sum()),
    }


# Robustness of the electrical measures: membrane resistances below the default (as factors of it; 0.1 and 0.2 give
# 2 and 4 kOhm cm2), thin neurites with half and twice their radius, coupling at these frequencies, and the
# electrical footprint of this many input sites.
ROBUST_RM_FACTORS = (0.05, 0.1, 0.2, 0.5)
# Mean conductance of an input synapse over time (pS), added at its node.
SYNAPSE_LOADS_PS = (1, 10)
THIN_RADIUS_UM = 0.25
FREQUENCIES_HZ = (0, 10, 50)
FOOTPRINT_SITES = 30
FOOTPRINT_RM_FACTOR = 0.2
# Other levels of the mixing index at which a mixing length is read.
MIXING_LEVELS = (0.6, 0.7, 0.9)
# The three cells of Seung (2025, preprint) and the factors of Rm that give his two parameter sets at our Ri
# (Rm / (4 Ri) = 20 cm, after Gouwens & Wilson, and 5 cm, after Meier & Borst).
SEUNG_CELLS = (
    ("Dm15", 720575940624368722),
    ("Dm6", 720575940627980968),
    ("Dm17", 720575940639823413),
)
SEUNG_RM_FACTORS = (0.8, 0.2)


def _tree_comp_at(edges, edge_g, gleak, memcap, hz):
    """Compartmentalization at a frequency: as comp of whole_skeleton_electrics, with the magnitude of the
    coupling |Z_jk| / sqrt(|Z_jj| |Z_kk|), which on a tree is the product over the edges between j and k.
    """
    count = len(gleak)
    g = np.asarray(edge_g, dtype=float).tolist()
    below = (gleak + 2j * np.pi * hz * memcap).tolist()
    branch = [0j] * count
    for p, c in reversed(edges):
        branch[c] = g[c] * below[c] / (g[c] + below[c])
        below[p] += branch[c]
    rest, above = [0j] * count, [0j] * count
    weight = [1.0] * count
    for p, c in edges:
        rest[c] = below[p] - branch[c] + above[p]
        above[c] = g[c] * rest[c] / (g[c] + rest[c])
        weight[c] = abs(g[c] / (g[c] + rest[c]) * g[c] / (g[c] + below[c])) ** 0.5
    area = gleak.sum()
    spread = _tree_spread(edges, weight, gleak)
    return float(1 - (gleak @ ((spread - gleak) / (area - gleak))) / area)


def _footprints(edges, up, down, length, sites, n_out):
    """Electrical footprint of each site: the connected part of the tree where a steady voltage change at the site
    keeps at least 1/e of its size. Medians over the sites of its cable length (µm), of the path distance that 90%
    of its nodes lie within (µm), and of the share of the cell's output synapses in it.
    """
    count = len(up)
    parent = np.full(count, -1)
    children = [[] for _ in range(count)]
    for p, c in edges:
        parent[c] = p
        children[p].append(c)
    cable, reach, outputs = [], [], []
    for site in sites:
        seen = {site: (1.0, 0.0)}
        stack = [site]
        while stack:
            node = stack.pop()
            ratio, distance = seen[node]
            steps = [(c, ratio * down[c], distance + length[c]) for c in children[node]]
            if parent[node] >= 0:
                steps.append((parent[node], ratio * up[node], distance + length[node]))
            for other, r, d in steps:
                if other not in seen and r >= 1 / np.e:
                    seen[other] = (r, d)
                    stack.append(other)
        nodes = np.fromiter(seen, dtype=int)
        cable.append(float(length[nodes].sum()))
        reach.append(float(np.percentile([seen[k][1] for k in nodes], 90)))
        outputs.append(float(n_out[nodes].sum() / max(n_out.sum(), 1)))
    return float(np.median(cable)), float(np.median(reach)), float(np.median(outputs))


def robustness_cell(rid, version):
    """The electrical measures of one FAFB cell under other assumptions (see the constants above)."""
    morphology, edges, root = skeletons.cell_skeleton(
        FAFB_DATASET, version, rid, SKELETON
    )
    coords = morphology[:, 2:5]
    parent, length, order = tree_arrays(morphology, edges)
    nodes = dict(
        zip(("in", "out"), skeletons.synapse_nodes(FAFB_DATASET, version, rid, coords))
    )
    n_in, n_out = (
        np.bincount(nodes[d], minlength=len(parent)).astype(float)
        for d in ("in", "out")
    )
    out = {"rid": int(rid), "nodes": int(len(parent)), "cable_um": float(length.sum())}
    # The synapse pairs of the mixing length, sampled as in the main measures.
    pairs = sampled_pairs(
        TreeDistances(parent, length, order),
        nodes["in"],
        nodes["out"],
        np.random.default_rng(0),
        MAX_PAIR_SYNAPSES,
    )
    for level in (MIXING_LEVEL,) + MIXING_LEVELS:
        out[f"mixing_length_um_{level}"] = mixing_length(pairs, level)
    base = whole_skeleton_electrics(morphology, edges, root, n_in, n_out)
    out.update(
        comp=base["comp"], multi_output=base["multi_output"], io_loss=base["io_loss"]
    )
    for factor in ROBUST_RM_FACTORS:
        e = whole_skeleton_electrics(morphology, edges, root, n_in, n_out, factor)
        out[f"comp_rm{factor}"] = e["comp"]
        out[f"multi_output_rm{factor}"] = e["multi_output"]
        out[f"io_loss_rm{factor}"] = e["io_loss"]
    edge_g, gleak, memcap = model.passive_properties(morphology, coords, edges, root)
    for ps in SYNAPSE_LOADS_PS:
        load = n_in * ps * 1e-12
        e = whole_skeleton_electrics(morphology, edges, root, n_in, n_out, load=load)
        out[f"comp_load{ps}"] = e["comp"]
        out[f"multi_output_load{ps}"] = e["multi_output"]
        out[f"load{ps}_share"] = float(load.sum() / (load.sum() + gleak.sum()))
    radius = morphology[:, 5]
    thin = (radius > 0) & (radius < THIN_RADIUS_UM)
    out["thin_cable_share"] = float(length[thin].sum() / max(length.sum(), 1e-9))
    for name, scale in (("half", 0.5), ("double", 2.0)):
        changed = morphology.copy()
        changed[thin, 5] *= scale
        e = whole_skeleton_electrics(changed, edges, root, n_in, n_out)
        out[f"comp_thin_{name}"] = e["comp"]
        out[f"multi_output_thin_{name}"] = e["multi_output"]
    for hz in FREQUENCIES_HZ:
        out[f"comp_{hz}hz"] = _tree_comp_at(edges, edge_g, gleak, memcap, hz)
    rng = np.random.default_rng(0)
    sites = (
        rng.choice(nodes["in"], min(FOOTPRINT_SITES, len(nodes["in"])), replace=False)
        if len(nodes["in"])
        else []
    )
    for name, factor in (
        ("", 1.0),
        (f"_rm{FOOTPRINT_RM_FACTOR}", FOOTPRINT_RM_FACTOR),
    ):
        up, down = model.edge_shares(edges, edge_g, gleak / factor)
        if len(sites):
            cable, reach, outputs = _footprints(
                edges, up, down, length, [int(s) for s in sites], n_out
            )
            out[f"footprint_cable_um{name}"] = cable
            out[f"footprint_reach_um{name}"] = reach
            out[f"footprint_outputs{name}"] = outputs
    return out


# Electrical compartments of a cell, as the Neuron Biophysics applet of Codex counts them: at these membrane resistances
# (factors of the default; 20, 10 and 4 kOhm cm2) and at this threshold.
COMPARTMENT_RM_FACTORS = (1, 0.5, 0.2)
COMPARTMENT_THRESHOLD = 1 / np.e


def compartments_cell(rid, version, skeleton=SKELETON):
    """Number of electrical compartments of one FAFB cell at each of COMPARTMENT_RM_FACTORS: the pieces within
    which, on average, at least the threshold share of the voltage at an input synapse arrives at an output synapse.
    skeleton: the skeleton of the measures, or skeletons.UNREPAIRED_SKELETON for the one without the
    repair.
    """
    morphology, edges, root = skeletons.cell_skeleton(
        FAFB_DATASET, version, rid, skeleton
    )
    coords = morphology[:, 2:5]
    n_in, n_out = (
        np.bincount(nodes, minlength=len(morphology)).astype(float)
        for nodes in skeletons.synapse_nodes(FAFB_DATASET, version, rid, coords)
    )
    edge_g, gleak, _ = model.passive_properties(morphology, coords, edges, root)
    counts = []
    for factor in COMPARTMENT_RM_FACTORS:
        shares = model.edge_shares(edges, edge_g, gleak / factor)
        _, thresholds = model.compartment_cuts(edges, root, *shares, n_in, n_out)
        counts.append(1 + int((thresholds < COMPARTMENT_THRESHOLD).sum()))
    return {"rid": int(rid), "compartments": counts}
