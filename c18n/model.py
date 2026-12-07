"""The passive cable model of a neuron on its skeleton, as in the Neuron Biophysics applet of Codex.

A skeleton is a tree of nodes with a position and a radius (µm). Every node is a cylinder of membrane with a leak
conductance and a capacitance, joined to its parent by an axial conductance. All functions take the tree as edges
(parent, child) in an order in which every parent comes before its children.
"""

from itertools import chain

import numpy as np

RM = 20000.0
RA = 200.0
CM = 1.0
# The coupling map shows at most this many parts per side; top-level branches with at least this
# share of the membrane are marked on it.
COUPLING_MAP_SIZE = 300
COUPLING_MAP_BRANCH_AREA = 0.03
# The coupling maps of the figures are drawn, as in the applet, from a skeleton reduced to this many nodes.
MAX_COMPARTMENTS = 3000
# Electrical compartments are found for thresholds up to this share.
MAX_COMPARTMENT_THRESHOLD = 0.99


def edge_array(edges):
    # The edges as an array of (parent, child) rows; much faster than np.asarray for many edges.
    flat = np.fromiter(chain.from_iterable(edges), np.int64, 2 * len(edges))
    return flat.reshape(-1, 2)


def injection_compartment(morphology, injection_swc_id=None):
    if injection_swc_id is not None:
        matches = np.flatnonzero(morphology[:, 0] == injection_swc_id)
        if matches.size:
            return int(matches[0])
    soma_indices = np.flatnonzero(morphology[:, 1] == 1)
    return int(soma_indices[0] if soma_indices.size else np.argmax(morphology[:, 5]))


def passive_properties(morphology, coords, edges, root_index):
    comp_count = morphology.shape[0]
    comp_diam = morphology[:, 5] * 2
    # Zero radii are missing data; they would isolate compartments and make the solve NaN.
    # Skeletons from _skeleton have them filled in, but for a root without a radius.
    valid = comp_diam > 0
    comp_diam = np.where(
        valid, comp_diam, np.median(comp_diam[valid]) if valid.any() else 1.0
    )
    comp_len = np.zeros(comp_count)
    edge_g = np.zeros(comp_count)
    parent, child = edge_array(edges).T
    offsets = coords[child] - coords[parent]
    comp_len[child] = np.maximum(np.sqrt((offsets**2).sum(axis=1)), 1e-9)
    # Axial conductance uses the compartment's own cross-section, as in Borst's model.
    edge_g[child] = (comp_diam[child] ** 2 * np.pi / 4) / comp_len[child] / RA * 1e-4

    # The root has no parent segment; it takes its first child's length (Borst: length[0] = length[1]).
    first_child = next((c for p, c in edges if p == root_index), None)
    comp_len[root_index] = comp_len[first_child] if first_child is not None else 1.0
    surface = comp_diam * np.pi * comp_len
    gleak = surface / (RM * 1e8)
    memcap = surface * CM * 1e-14
    return edge_g, gleak, memcap


def simplify_morphology(morphology, edges, root_index, keep, max_model_nodes):
    """Reduce to at most max_model_nodes compartments, keeping root and keep nodes.

    Returns the reduced tree and, for every original node, the compartment that holds its
    membrane (the node itself if kept, otherwise its nearest kept ancestor).
    """
    comp_count = morphology.shape[0]
    edge_g, gleak, memcap = passive_properties(
        morphology, morphology[:, 2:5], edges, root_index
    )
    if comp_count <= max_model_nodes:
        owner = np.arange(comp_count)
        return morphology, edges, root_index, owner, edge_g, gleak, memcap

    parent = [-1] * comp_count
    child_counts = [0] * comp_count
    for p, c in edges:
        parent[c] = p
        child_counts[p] += 1

    ordered_nodes = [root_index] + [child for _, child in edges]
    order_index = [0] * comp_count
    for i, node in enumerate(ordered_nodes):
        order_index[node] = i

    # Sample half the budget, then keep every point where sampled paths merge.
    # Without those branch points, sibling paths would not share their trunk's resistance.
    # Closing a set of k nodes on a tree adds at most k - 1, so the budget holds.
    sample = max_model_nodes // 2
    forced = {root_index, *keep}
    leaf_nodes = [node for node in ordered_nodes if child_counts[node] == 0]
    leaf_count = min(len(leaf_nodes), sample // 3)
    ordered_count = sample - len(forced) - leaf_count
    selected = set(forced)
    if ordered_count > 0:
        selected.update(
            np.asarray(ordered_nodes)[
                np.linspace(0, len(ordered_nodes) - 1, ordered_count, dtype=int)
            ]
        )
    if leaf_count > 0:
        selected.update(
            np.asarray(leaf_nodes)[
                np.linspace(0, len(leaf_nodes) - 1, leaf_count, dtype=int)
            ]
        )
    has_selected = [False] * comp_count
    for node in selected:
        has_selected[node] = True
    selected_branches = [0] * comp_count
    for p, c in reversed(edges):
        if has_selected[c]:
            selected_branches[p] += 1
            has_selected[p] = True
    selected.update(node for node, count in enumerate(selected_branches) if count > 1)

    selected = sorted(map(int, selected), key=lambda i: order_index[i])
    selected_set = set(selected)
    old_to_new = {old: new for new, old in enumerate(selected)}
    edge_g_list = edge_g.tolist()
    owner = [-1] * comp_count
    for old in ordered_nodes:
        owner[old] = old_to_new[old] if old in selected_set else owner[parent[old]]
    owner = np.asarray(owner)
    new_gleak = np.bincount(owner, weights=gleak, minlength=len(selected))
    new_memcap = np.bincount(owner, weights=memcap, minlength=len(selected))

    new_edges = []
    new_edge_g = np.zeros(len(selected))
    for old in selected:
        if old == root_index:
            continue
        # Axial resistances add in series up to the nearest kept ancestor.
        resistance = 0.0
        node = old
        while True:
            resistance += 1 / edge_g_list[node]
            node = parent[node]
            if node in selected_set:
                new_edges.append([old_to_new[node], old_to_new[old]])
                new_edge_g[old_to_new[old]] = 1 / resistance
                break

    return (
        morphology[selected],
        new_edges,
        old_to_new[root_index],
        owner,
        new_edge_g,
        new_gleak,
        new_memcap,
    )


def _tree_solver(edges, root_index, edge_g, gleak):
    """Linear solves for the tree-shaped conductance matrix (Hines elimination).

    Returns the passive diagonal plus factor and solve functions; voltages are in volts.
    """
    comp_count = len(gleak)
    parent, child = edge_array(edges).T
    diagonal = gleak + np.bincount(parent, weights=edge_g[child], minlength=comp_count)
    diagonal[child] += edge_g[child]
    g = edge_g.tolist()
    reversed_edges = edges[::-1]

    def factor(matrix_diagonal):
        d = matrix_diagonal.tolist()
        factors = [0.0] * comp_count
        for parent, child in reversed_edges:
            factors[child] = g[child] / d[child]
            d[parent] -= g[child] * factors[child]
        return d, factors

    def solve(factorization, rhs):
        d, factors = factorization
        b = rhs.tolist()
        for parent, child in reversed_edges:
            b[parent] += b[child] * factors[child]
        solution = [0.0] * comp_count
        solution[root_index] = b[root_index] / d[root_index]
        for parent, child in edges:
            solution[child] = (b[child] + g[child] * solution[parent]) / d[child]
        return np.asarray(solution)

    return diagonal, factor, solve


def steady_state(edges, root_index, injection, edge_g, gleak, current_pa):
    """Passive steady-state voltage (mV) for a constant current split by injection."""
    diagonal, factor, solve = _tree_solver(edges, root_index, edge_g, gleak)
    return 1000 * solve(factor(diagonal), current_pa * 1e-12 * np.asarray(injection))


def transfer_resistances(edges, edge_g, gleak):
    """Steady-state transfer resistances R_ij: voltage at i per unit current injected at j.

    Hines elimination (see _tree_solver) on all unit currents at once, a row per compartment;
    edges are (parent, child), each parent before its children.
    """
    count = len(gleak)
    parent, child = edge_array(edges).T
    diagonal = np.asarray(gleak, dtype=float).copy()
    np.add.at(diagonal, parent, edge_g[child])
    np.add.at(diagonal, child, edge_g[child])
    d, g = diagonal.tolist(), np.asarray(edge_g, dtype=float).tolist()
    resistances = np.eye(count)
    for p, c in reversed(edges):
        factor = g[c] / d[c]
        d[p] -= g[c] * factor
        resistances[p] += factor * resistances[c]
    root = int(np.flatnonzero(np.bincount(child, minlength=count) == 0)[0])
    resistances[root] /= d[root]
    for p, c in edges:
        resistances[c] += g[c] * resistances[p]
        resistances[c] /= d[c]
    return resistances


def coupling(edges, edge_g, gleak, resistances=None):
    """Normalized coupling C_ij = R_ij / sqrt(R_ii R_jj) from the transfer resistances (Borst).

    1 between parts that share one voltage, toward 0 between electrically isolated parts.
    """
    if resistances is None:
        resistances = transfer_resistances(edges, edge_g, gleak)
    scale = np.sqrt(np.diag(resistances))
    return resistances / np.outer(scale, scale)


def edge_shares(edges, edge_g, gleak):
    """Share of a steady voltage change that crosses each edge, each way, by the edge's child node.

    up: from the child to its parent (R_pc / R_cc); down: from the parent to the child
    (R_pc / R_pp). Along any path of the tree the shares multiply. Two passes over the tree, so
    this also runs on skeletons too large for the transfer resistances.
    """
    count = len(gleak)
    g = np.asarray(edge_g, dtype=float).tolist()
    # Conductance to ground of each node's subtree seen at the node, and seen through its edge.
    below = np.asarray(gleak, dtype=float).tolist()
    branch = [0.0] * count
    for p, c in reversed(edges):
        branch[c] = g[c] * below[c] / (g[c] + below[c])
        below[p] += branch[c]
    # Conductance of the rest of the cell seen at each node's parent.
    rest = [0.0] * count
    up, down = [1.0] * count, [1.0] * count
    for p, c in edges:
        rest[c] = below[p] - branch[c]
        # The root has no edge above it.
        if g[p]:
            rest[c] += g[p] * rest[p] / (g[p] + rest[p])
        up[c] = g[c] / (g[c] + rest[c])
        down[c] = g[c] / (g[c] + below[c])
    return np.asarray(up), np.asarray(down)


def _synapse_tree(edges, root_index, up, down, synaptic):
    """The tree of the nodes that matter for the compartments, without the rest of the skeleton.

    Kept: nodes with synapses and the branch points between them. Returns the kept nodes (each
    after its parent), each one's parent among them (-1 for the first), the shares along the run of
    edges up to that parent, and the weakest edge of the run (by its child node), where a cut
    between the two is placed.
    """
    count = len(synaptic)
    below, sides = list(synaptic), [0] * count
    for p, c in reversed(edges):
        if below[c]:
            below[p] = True
            sides[p] += 1
    index = [-1] * count
    anchor, run_up, run_down = [-1] * count, [1.0] * count, [1.0] * count
    weakest, weakest_share = [-1] * count, [np.inf] * count
    nodes, parents, ups, downs, cut_nodes = [], [], [], [], []

    def keep(node):
        index[node] = len(nodes)
        nodes.append(node)
        parents.append(anchor[node])
        ups.append(run_up[node])
        downs.append(run_down[node])
        cut_nodes.append(weakest[node])

    if synaptic[root_index] or sides[root_index] > 1:
        keep(root_index)
    for p, c in edges:
        share = up[c] * down[c]
        if index[p] >= 0:
            anchor[c], run_up[c], run_down[c] = index[p], up[c], down[c]
            weakest[c], weakest_share[c] = c, share
        else:
            anchor[c] = anchor[p]
            run_up[c], run_down[c] = run_up[p] * up[c], run_down[p] * down[c]
            weakest[c], weakest_share[c] = (
                (c, share)
                if share < weakest_share[p]
                else (weakest[p], weakest_share[p])
            )
        if synaptic[c] or sides[c] > 1:
            keep(c)
    return nodes, parents, ups, downs, cut_nodes


def compartment_cuts(edges, root_index, up, down, inputs, outputs):
    """The electrical compartments of a cell at every threshold, as the edges cut to make them.

    A piece of the cell is one compartment at threshold t if the mean share of a steady voltage
    change at its input synapses that arrives at its output synapses, over all its input-output
    synapse pairs, is at least t (or if it has no such pair). A piece below t is cut at the edge
    that leaves the highest mean over the pairs that stay together, both sides keeping synapses,
    and its two parts are tested again (an edge that leaves no pair together counts as the
    highest mean; of several such, the first in node order is cut). The cuts do not depend on t, so the compartments at a
    higher threshold lie within those at a lower one.

    inputs, outputs: synapses per node. Returns, per node, the threshold above which the edge to
    its parent is cut (inf when it never is, up to MAX_COMPARTMENT_THRESHOLD), and the
    cut thresholds in ascending order: the cell has 1 + (thresholds < t) compartments at t.
    """
    cut = np.full(len(up), np.inf)
    nodes, parent, up, down, cut_nodes = _synapse_tree(
        edges,
        root_index,
        up.tolist(),
        down.tolist(),
        ((np.asarray(inputs) + np.asarray(outputs)) > 0).tolist(),
    )
    count = len(nodes)
    children = [[] for _ in range(count)]
    for node in range(1, count):
        children[parent[node]].append(node)
    own_inputs = np.asarray(inputs, dtype=float)[nodes].tolist()
    own_outputs = np.asarray(outputs, dtype=float)[nodes].tolist()
    # Per node, over its subtree within its piece: input and output synapses (ins, outs), the
    # inputs' shares arriving at the node (arriving), the node's shares arriving at the outputs
    # (leaving) and the shares summed over input-output pairs (within). The sums over pairs come
    # from these sums per node: the share from j to k is the share from j to a node on the path
    # times the share from that node to k. all_arriving, all_leaving: over the whole piece.
    ins, outs, arriving, leaving, within, all_arriving, all_leaving = (
        [0.0] * count for _ in range(7)
    )
    label = [0] * count
    thresholds = []

    def gather(v):
        # The sums of a node from those of its children in its piece.
        piece = label[v]
        a = i = own_inputs[v]
        b = o = own_outputs[v]
        w = a * b
        for c in children[v]:
            if label[c] == piece:
                from_child, to_child = arriving[c] * up[c], leaving[c] * down[c]
                w += within[c] + a * to_child + from_child * b
                a += from_child
                b += to_child
                i += ins[c]
                o += outs[c]
        ins[v], outs[v], arriving[v], leaving[v], within[v] = i, o, a, b, w

    for v in reversed(range(count)):
        gather(v)
    # Pieces to test: their nodes (each before its children) and the threshold above which the
    # piece exists.
    todo = [(list(range(count)), 0.0)] if count else []
    while todo:
        members, floor = todo.pop()
        root = members[0]
        total, all_ins, all_outs = within[root], ins[root], outs[root]
        pairs = all_ins * all_outs
        if not pairs or total >= MAX_COMPARTMENT_THRESHOLD * pairs:
            continue
        # The best edge to cut, by its child node.
        all_arriving[root], all_leaving[root] = arriving[root], leaving[root]
        best, best_mean = -1, -np.inf
        for c in members[1:]:
            v = parent[c]
            from_child, to_child = arriving[c] * up[c], leaving[c] * down[c]
            # The rest of the piece, seen from the parent.
            from_rest, to_rest = all_arriving[v] - from_child, all_leaving[v] - to_child
            all_arriving[c] = arriving[c] + from_rest * down[c]
            all_leaving[c] = leaving[c] + to_rest * up[c]
            i, o = ins[c], outs[c]
            if i + o == 0 or all_ins - i + all_outs - o == 0:
                continue
            # Pairs that stay together, and their shares: all but those across the edge.
            kept = i * o + (all_ins - i) * (all_outs - o)
            mean = (
                (total - from_child * to_rest - from_rest * to_child) / kept
                if kept
                else np.inf
            )
            if mean > best_mean:
                best, best_mean = c, mean
        if best < 0:
            continue
        # A piece exists only above its parent piece's threshold.
        threshold = max(total / pairs, floor)
        thresholds.append(threshold)
        cut[cut_nodes[best]] = threshold
        piece, branch = label[root], [best]
        for v in branch:
            label[v] = len(thresholds)
            for c in children[v]:
                if label[c] == piece:
                    branch.append(c)
        # Only the nodes above the cut lose part of their subtree.
        v = parent[best]
        while True:
            gather(v)
            if v == root:
                break
            v = parent[v]
        rest = [v for v in members if label[v] == piece]
        todo += [(rest, threshold), (branch, threshold)]
    return cut, np.sort(thresholds)


def tree_order(edges, gleak, soma):
    """Compartments in depth-first order from the soma, larger branches (by membrane area) first.

    Each branch's subtree is one contiguous run at every level of the tree. Also returns the
    first compartment of each top-level branch that holds at least
    COUPLING_MAP_BRANCH_AREA of the membrane, in order.
    """
    comp_count = len(gleak)
    area = np.asarray(gleak, dtype=float)
    neighbors = [[] for _ in range(comp_count)]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    parent = [-1] * comp_count
    breadth_first = [soma]
    for node in breadth_first:
        for other in neighbors[node]:
            if other != parent[node] and other != soma:
                parent[other] = node
                breadth_first.append(other)
    subtree_area = area.copy()
    for node in reversed(breadth_first[1:]):
        subtree_area[parent[node]] += subtree_area[node]
    children = [[] for _ in range(comp_count)]
    for node in breadth_first[1:]:
        children[parent[node]].append(node)
    order, stack = [], [soma]
    while stack:
        node = stack.pop()
        order.append(node)
        # Pushed smallest first, so the largest branch comes next.
        stack.extend(sorted(children[node], key=lambda c: subtree_area[c]))
    branch_heads = [
        node
        for node in order
        if parent[node] == soma
        and subtree_area[node] >= COUPLING_MAP_BRANCH_AREA * area.sum()
    ]
    return np.asarray(order), branch_heads


def _order_parts(order, weights, size):
    """Cut `order` into up to `size` parts holding equal shares of `weights`.

    Each compartment's part is set by the middle of its weight along the order; a compartment
    heavier than one part keeps a part of its own, so fewer parts result. Compartments without
    weight belong to no part (-1). Returns each compartment's part.
    """
    ordered = np.asarray(weights, dtype=float)[order]
    middle = (np.cumsum(ordered) - ordered / 2) / ordered.sum()
    bins = np.minimum((middle * size).astype(int), size - 1)
    kept = ordered > 0
    ordered_part = np.full(len(order), -1)
    ordered_part[kept] = np.unique(bins[kept], return_inverse=True)[1]
    part = np.empty(len(order), dtype=int)
    part[order] = ordered_part
    return part


def part_sums(matrix, part, shares):
    # Row p: the rows of matrix of part p's compartments, each times its share, summed.
    by_part = np.argsort(part, kind="stable")
    ends = np.searchsorted(part[by_part], np.arange(part.max() + 2))
    groups = np.split(by_part, ends)[1:-1]
    return np.stack([shares[rows] @ matrix[rows] for rows in groups])


def _branch_starts(order, part, branch_heads):
    # The first part at or after each branch head along the order.
    ordered_part = part[order]
    position = np.empty(len(order), dtype=int)
    position[order] = np.arange(len(order))
    starts = set()
    for head in branch_heads:
        later = ordered_part[position[head] :]
        later = later[later >= 0]
        if len(later):
            starts.add(int(later[0]))
    return sorted(starts)


def map_parts(
    order,
    row_weights,
    column_weights,
    branch_heads=(),
    size=COUPLING_MAP_SIZE,
):
    """Rows and columns of a heatmap between up to `size` parts of the cell along `order`.

    Rows cut the order into parts of equal row weight (e.g. membrane area or input synapses),
    columns into parts of equal column weight. Returns, for the rows and for the columns, each
    compartment's part (-1 for none) and its share of the part's weight (see part_sums), and
    the layout payload: each compartment's row and column part and the parts where
    branch_heads start.
    """
    sides, layout = [], {}
    for side, weights in (("row", row_weights), ("column", column_weights)):
        part = _order_parts(order, weights, size)
        # Each compartment's share of its part's weight, summing to 1 per part (0 in no part).
        shares = np.where(part >= 0, weights, 0.0)
        shares /= np.bincount(np.maximum(part, 0), weights=shares)[part]
        sides.append((part, shares))
        layout[f"{side}Parts"] = part.tolist()
        layout[f"{side}BranchStarts"] = _branch_starts(order, part, branch_heads)
    return *sides, layout
