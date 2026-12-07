"""The skeleton of a cell as the model takes it, and the synapses on it.

The skeleton is the SWC file of the dataset, made from the mesh of the cell, with missing radii filled in and its
broken branches reconnected (make_repaired_skeleton). Synapses sit on their nearest skeleton node.
"""

import gzip
import io
import sys
from functools import lru_cache

import numpy as np
import requests

from c18n.data import (
    DATASET_VOXEL_SIZE_NM,
    FLYWIRE_DATA_BUCKET,
    GCS_BASE_URL,
    MAOL_DATASET,
    load_synapse_positions,
    segmentation_layer_source,
    url_for_skeleton,
)
from c18n.meshes import load_mesh
from c18n.model import (
    edge_array,
    injection_compartment,
    passive_properties,
    steady_state,
)

# Model geometry is in micrometers, as in Axel Borst's compartmental model; SWCs and meshes are in nm.
COORD_SCALE = 0.001
# Janelia SWCs use isotropic voxels; FlyWire SWCs use nanometers.
SWC_VOXEL_UNIT_DATASETS = {MAOL_DATASET}
# Pinched skeleton runs (see _heal_pinched_runs): up to this many consecutive nodes thinner than
# this fraction of both bounding trunk nodes, which must be thicker than this radius (µm).
PINCH_MAX_RUN = 5
PINCH_RATIO = 0.25
PINCH_MIN_TRUNK_UM = 1.0
# Larger meshes are coarsened to this many vertices.
MAX_MESH_VERTICES = 1_000_000
# The dataset's skeleton with its broken branches reconnected (see repaired_skeleton).
REPAIRED_SKELETON = "repaired"
# Names the dataset's own skeleton where the repaired one is the default.
UNREPAIRED_SKELETON = "mesh"
# A branch end inside another branch is joined to it when the tree links the two only through a
# node thinner than this fraction of both (see _reconnect_branch_ends).
RECONNECT_RATIO = 0.5
# A branch end whose skeleton stops short of the branch it belongs to is found on the mesh, up
# to this many of its radii away, where its surface meets another branch's in more than half
# of this many directions around it (see _torn_branch_ends).
RECONNECT_REACH = 8
RECONNECT_SECTORS = 8
# A trunk: a run of nodes at least RECONNECT_RATIO times as thick as one of them, this many
# of its radii long. Shorter thick runs are terminals, which touch their neighbors without being one.
TRUNK_RUN = 10
# Two trunk nodes are looked at as the two sides of a tear when closer than this many radii of the thinner.
TRUNK_REACH = 3
# The tree path between them is then a detour: this many times longer than that.
TRUNK_DETOUR = 10
# A branch is cut where, with current injected at the soma, the voltages of its two sides differ by
# more than this factor, and the mesh joins them over at least this share of the way around the
# thinner side.
CUT_VOLTAGE_STEP = 3
CUT_WIDTH = 0.7
# The meshes and repaired skeletons of the largest cells were made ahead, with the code of this
# module, and are read from the storage of Codex; those of the other cells are made here.
MADE_AHEAD_URL = f"{GCS_BASE_URL}/{FLYWIRE_DATA_BUCKET}/codex/biophysics"
# Part of the path of the skeletons made ahead: the version of the repair that made them.
REPAIR_VERSION = 1


def _packed_mesh(vertices, faces):
    # Gzipped vertex count, XYZ float32 vertices, then uint32 triangle indices.
    # Level 1 is fast and shrinks typical meshes about 2.5x.
    vertices = np.asarray(vertices, dtype="<f4")
    return gzip.compress(
        np.asarray([len(vertices)], dtype="<u4").tobytes()
        + vertices.tobytes()
        + np.asarray(faces, dtype="<u4").tobytes(),
        compresslevel=1,
    )


_MADE_AHEAD_SESSION = requests.Session()


def _made_ahead(path):
    """What was made ahead for a cell, or None where nothing was (or it cannot be read): it is
    then made as for any other cell."""
    try:
        with _MADE_AHEAD_SESSION.get(
            f"{MADE_AHEAD_URL}/{path}", timeout=20
        ) as response:
            if response.status_code == 200:
                return response.content
            # 404: nothing was made ahead for the cell, as for most.
            failure = response.status_code != 404 and response.status_code
    except requests.RequestException as error:
        failure = repr(error)
    if failure:
        print(f"Could not read made-ahead {path}: {failure}", file=sys.stderr)
    return None


def made_ahead_mesh_path(dataset, version, cell_id):
    # Names the size of the mesh: another size is not read as this one.
    return f"{dataset}/{version}/mesh_{MAX_MESH_VERTICES}/{cell_id}.mesh"


def made_ahead_skeleton_path(dataset, version, cell_id):
    return f"{dataset}/{version}/repaired_{REPAIR_VERSION}/{cell_id}.npz"


def make_mesh(dataset, version, cell_id, max_vertices):
    # The finest stored level near the budget (about 4 Draco bytes per vertex), then coarsened.
    vertices, faces = _coarsen_mesh(
        *load_mesh(
            segmentation_layer_source(dataset, version),
            cell_id,
            max_draco_bytes=4 * max_vertices,
        ),
        max_vertices,
    )
    return _packed_mesh(vertices * COORD_SCALE, faces)


@lru_cache(maxsize=16)
def cell_mesh(dataset, version, cell_id, max_vertices):
    made_ahead = max_vertices == MAX_MESH_VERTICES and _made_ahead(
        made_ahead_mesh_path(dataset, version, cell_id)
    )
    return made_ahead or make_mesh(dataset, version, cell_id, max_vertices)


def _coarsen_mesh(vertices, faces, max_vertices):
    """Merge vertices on a grid until at most max_vertices remain (vertex clustering)."""
    if len(vertices) <= max_vertices:
        return vertices, faces
    vertices = np.asarray(vertices, dtype=np.float64)
    # Surface vertex count falls with the grid area: start near the target cell size.
    edges = vertices[faces[:, 0]] - vertices[faces[:, 1]]
    cell = np.linalg.norm(edges, axis=1).mean() * np.sqrt(len(vertices) / max_vertices)
    offset = vertices - vertices.min(axis=0)
    while True:
        grid = np.floor(offset / cell).astype(np.int64)
        keys = (grid[:, 0] << 42) | (grid[:, 1] << 21) | grid[:, 2]
        _, group = np.unique(keys, return_inverse=True)
        group = group.ravel()
        if group.max() < max_vertices:
            break
        cell *= 1.1
    # Each merged vertex sits at the mean of its group; collapsed triangles are dropped.
    counts = np.bincount(group)
    merged = np.stack(
        [np.bincount(group, weights=vertices[:, k]) for k in range(3)], axis=1
    )
    faces = group[faces]
    faces = faces[
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    ]
    return merged / counts[:, None], faces


def _load_swc_lines(skeleton_url):
    with requests.get(skeleton_url, timeout=20) as response:
        if response.status_code == 404:
            raise FileNotFoundError(skeleton_url)
        response.raise_for_status()
        # Decoded directly: response.text would first guess the encoding, which takes seconds for
        # the skeletons of the largest cells.
        return response.content.decode("utf-8", errors="replace").splitlines()


def _parse_swc_lines(swc_lines, nm_per_unit=1):
    text = "\n".join(
        line for line in swc_lines if line.strip() and not line.lstrip().startswith("#")
    )
    if not text:
        raise ValueError("SWC data is empty")
    values = np.fromstring(text, sep=" ")
    if values.size % 7:
        morphology = np.loadtxt(io.StringIO(text))
    else:
        morphology = values.reshape((-1, 7))
    morphology = np.atleast_2d(morphology)[:, :7]
    if morphology.shape[0] == 0 or morphology.shape[1] != 7:
        raise ValueError("SWC data must have 7 columns")
    morphology[:, 2:6] *= nm_per_unit * COORD_SCALE
    return morphology


def _swc_edges_and_root(morphology):
    id_to_index = {i: n for n, i in enumerate(morphology[:, 0].astype(int).tolist())}
    root_index, edges = None, []
    for child_index, parent_id in enumerate(morphology[:, 6].astype(int).tolist()):
        if parent_id < 0:
            root_index = child_index if root_index is None else root_index
        elif parent_id in id_to_index:
            edges.append([id_to_index[parent_id], child_index])
    return edges, 0 if root_index is None else root_index


def _oriented_tree_edges(edges, root_index, coords):
    comp_count = len(coords)
    neighbors = [[] for _ in range(comp_count)]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)

    ordered_edges = []
    seen = [False] * comp_count

    def walk(start):
        seen[start] = True
        stack = [start]
        while stack:
            parent = stack.pop()
            for child in neighbors[parent]:
                if seen[child]:
                    continue
                seen[child] = True
                ordered_edges.append([parent, child])
                stack.append(child)

    walk(root_index)
    # Some SWCs have detached fragments; join each at its closest point to the tree.
    for node in range(comp_count):
        if seen[node]:
            continue
        fragment, stack, in_fragment = [node], [node], {node}
        while stack:
            for other in neighbors[stack.pop()]:
                if other not in in_fragment:
                    in_fragment.add(other)
                    fragment.append(other)
                    stack.append(other)
        connected = np.flatnonzero(seen)
        nearest = connected[_nearest_brute_force(coords[fragment], coords[connected])]
        best = int(np.argmin(((coords[fragment] - coords[nearest]) ** 2).sum(axis=1)))
        ordered_edges.append([int(nearest[best]), fragment[best]])
        walk(fragment[best])
    return ordered_edges


class _NoSynapseData(Exception):
    pass


@lru_cache(maxsize=64)
def _cached_synapses(dataset, version, cell_id, direction):
    scale = np.asarray(DATASET_VOXEL_SIZE_NM[dataset]) * COORD_SCALE
    points_by_partner = {
        partner: np.asarray(points, float) * scale
        for partner, points in load_synapse_positions(
            dataset, version, cell_id, direction
        ).items()
    }
    # A cell without synapse data is not kept in the cache.
    if not points_by_partner:
        raise _NoSynapseData
    return points_by_partner


def synapses_by_partner(dataset, version, cell_id, direction):
    """Synapse positions ("in" or "out") keyed by partner cell ID ({} when unavailable)."""
    try:
        return _cached_synapses(dataset, version, cell_id, direction)
    except _NoSynapseData:
        return {}


def synapse_points(points_by_partner, partners=None):
    arrays = [
        points_by_partner[partner]
        for partner in (points_by_partner if partners is None else partners)
    ]
    return np.concatenate(arrays) if arrays else np.empty((0, 3))


def synapse_nodes(dataset, version, cell_id, coords):
    """The nearest skeleton node of every input synapse and of every output synapse of a cell, as indices into
    coords (the node positions, µm): (input nodes, output nodes). The synapses per node are
    np.bincount(nodes, minlength=len(coords)).
    """
    return tuple(
        nearest_nodes(
            synapse_points(synapses_by_partner(dataset, version, cell_id, direction)),
            coords,
        )
        for direction in ("in", "out")
    )


def _nearest_brute_force(points, coords):
    """Index of the nearest coordinate for each point, by brute force."""
    # Centered float64 keeps |c|^2 - 2 p.c exact enough at ~1 mm coordinates (float32 is not).
    center = coords.mean(axis=0)
    coords = np.asarray(coords, dtype=float) - center
    points = np.asarray(points, dtype=float).reshape(-1, 3) - center
    scaled = -2 * coords.T
    norms = (coords**2).sum(axis=1)
    nearest = np.empty(len(points), dtype=np.intp)
    # |p|^2 is constant per row and does not affect argmin; about 64 MB of distances per chunk.
    rows = max(1, 2**23 // len(coords))
    for start in range(0, len(points), rows):
        distances = points[start : start + rows] @ scaled
        distances += norms
        nearest[start : start + rows] = distances.argmin(axis=1)
    return nearest


def _update_nearest(points, coords, order, searched, low, counts, best, nearest):
    """Check each searched point's candidates (counts[i] sorted nodes from low[i] on) in place."""
    # Candidates grouped by point, each group a run of nodes in one grid cell.
    starts = np.cumsum(counts) - counts
    which = np.repeat(np.arange(len(searched)), counts)
    candidates = order[np.repeat(low - starts, counts) + np.arange(counts.sum())]
    distances = ((points[searched[which]] - coords[candidates]) ** 2).sum(axis=1)
    closest = np.minimum.reduceat(distances, starts)
    # The first candidate of each group at its minimum.
    hits = np.flatnonzero(distances == closest[which])
    first = hits[np.r_[True, which[hits][1:] != which[hits][:-1]]]
    closer = closest < best[searched]
    best[searched[closer]] = closest[closer]
    nearest[searched[closer]] = candidates[first][closer]


def nearest_nodes(points, coords, cell_um=1.0):
    """Index of the nearest coordinate for each point (exact).

    Candidates come from the 3x3x3 grid cells around each point, skipping cells farther than the
    best candidate so far; a candidate within cell_um is provably nearest. Points without one are
    searched again on a grid three times coarser, or against all nodes when that is cheaper.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    origin = coords.min(axis=0)
    node_cells = np.floor((coords - origin) / cell_um).astype(np.int64)
    # One empty cell of margin on each side keeps every neighbor key in range.
    dims = node_cells.max(axis=0) + 3
    node_keys = np.ravel_multi_index((node_cells + 1).T, dims)
    order = np.argsort(node_keys, kind="stable")
    # The occupied grid cells, each with its run of the sorted nodes.
    cell_keys, cell_low, cell_counts = np.unique(
        node_keys[order], return_index=True, return_counts=True
    )
    scaled = (points - origin) / cell_um
    point_cells = np.floor(scaled).astype(np.int64)
    inner = np.flatnonzero(((point_cells >= 0) & (point_cells < dims - 2)).all(axis=1))
    # Each point's distance to the lower and upper faces of its grid cell, per axis.
    within = (scaled - point_cells)[inner] * cell_um
    faces = {-1: within, 0: np.zeros_like(within), 1: cell_um - within}
    nearest = np.full(len(points), -1)
    best = np.full(len(points), np.inf)
    checked = 0
    # The point's own cell first, then neighbors closer than the best candidate so far.
    offsets = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), axis=-1).reshape(-1, 3)
    for offset in offsets[np.argsort(np.abs(offsets).sum(axis=1), kind="stable")]:
        gap = sum(faces[o][:, axis] ** 2 for axis, o in enumerate(offset))
        near = gap < best[inner]
        keys = np.ravel_multi_index((point_cells[inner[near]] + 1 + offset).T, dims)
        at = np.minimum(np.searchsorted(cell_keys, keys), len(cell_keys) - 1)
        found = cell_keys[at] == keys
        if not found.any():
            continue
        at = at[found]
        searched, low, counts = inner[near][found], cell_low[at], cell_counts[at]
        # A candidate costs about as much as 16 nodes checked by brute force; past that (crowded
        # cells of a coarse grid), checking all nodes is faster.
        checked += counts.sum()
        if 16 * checked > len(points) * len(coords):
            return _nearest_brute_force(points, coords)
        # Points in chunks of about 2**21 candidates, so coarse grids with crowded cells stay small.
        ends = np.cumsum(counts)
        cuts = np.searchsorted(ends, np.arange(2**21, ends[-1], 2**21), "right")
        for chunk in np.split(np.arange(len(searched)), cuts):
            if len(chunk):
                _update_nearest(
                    points,
                    coords,
                    order,
                    searched[chunk],
                    low[chunk],
                    counts[chunk],
                    best,
                    nearest,
                )
    unresolved = np.flatnonzero(best > cell_um**2)
    if not len(unresolved):
        return nearest
    # Checking all nodes is cheapest for few points, and the only way for points far outside
    # the cell, where coarser grids do not help.
    if len(unresolved) * len(coords) <= 2**27 or cell_um > np.ptp(coords, axis=0).max():
        nearest[unresolved] = _nearest_brute_force(points[unresolved], coords)
    else:
        nearest[unresolved] = nearest_nodes(points[unresolved], coords, 3 * cell_um)
    return nearest


def _heal_pinched_runs(morphology, edges):
    """Give pinched skeleton runs the radius of the trunk around them (in place).

    Skeletonization sometimes routes a thick trunk through a few nodes on the membrane surface
    with tiny radii (e.g. 0.15 µm inside a 3 µm axon); since each compartment's axial conductance
    uses its own cross-section, they act as a break in the cell. A pinched run is a path of up to
    PINCH_MAX_RUN nodes between two nodes thicker than PINCH_MIN_TRUNK_UM,
    all thinner than PINCH_RATIO times the thinner of the two; it takes that thinner
    radius. The path may pass branch points (a pinched branch point is on a run to each thick
    node below it and takes the largest of their radii); branches leaving it that reach no thick
    node stay as they are. Decisions use the original radii.
    Returns the number of healed nodes.
    """
    radius = morphology[:, 5].copy()
    children = [[] for _ in range(len(radius))]
    for parent, child in edges:
        children[parent].append(child)
    healed = set()
    for top in np.flatnonzero(radius > PINCH_MIN_TRUNK_UM):
        # Each thin path below the top node, with the node it has reached.
        paths = [(node, []) for node in children[top]]
        while paths:
            node, run = paths.pop()
            if (
                children[node]
                and len(run) < PINCH_MAX_RUN
                and 0 < radius[node] < PINCH_RATIO * radius[top]
            ):
                paths.extend((child, run + [node]) for child in children[node])
                continue
            # The run must end in a thick node and be thin relative to both ends.
            bottom = min(radius[top], radius[node])
            if (
                run
                and radius[node] > PINCH_MIN_TRUNK_UM
                and radius[run].max() < PINCH_RATIO * bottom
            ):
                morphology[run, 5] = np.maximum(morphology[run, 5], bottom)
                healed.update(run)
    return len(healed)


def _fill_missing_radii(morphology, edges):
    """Give nodes without a radius (zero in the SWC file) that of the node above them (in place).

    The cell's median radius (see passive_properties) would make such a node inside a thick
    branch act like a break in the cell. Nodes with no radius anywhere above them (a root without
    one, and such nodes right below it) keep the median.
    """
    radius = morphology[:, 5].tolist()
    for parent, child in edges:
        if not radius[child] > 0 and radius[parent] > 0:
            radius[child] = radius[parent]
    morphology[:, 5] = radius


def _skeleton(swc_lines, nm_per_unit=1):
    morphology = _parse_swc_lines(swc_lines, nm_per_unit)
    edges, root_index = _swc_edges_and_root(morphology)
    edges = _oriented_tree_edges(edges, root_index, morphology[:, 2:5])
    _fill_missing_radii(morphology, edges)
    _heal_pinched_runs(morphology, edges)
    morphology.flags.writeable = False
    return morphology, edges, root_index


@lru_cache(maxsize=8)
def _skeleton_for_url(skeleton_url, nm_per_unit):
    return _skeleton(_load_swc_lines(skeleton_url), nm_per_unit)


def _touching_nodes(coords, radius, tips):
    """Pairs (tip, node) whose centers are closer than the smaller of their two radii.

    A grid search: each tip looks in the 3x3x3 grid cells around it, on a grid at least as coarse
    as its radius (grids double in size, so that thin tips look at few nodes).
    """
    finest = 0.25
    level = np.maximum(0, np.ceil(np.log2(radius[tips] / finest))).astype(int)
    nodes = np.flatnonzero(radius > 0)
    origin = coords.min(axis=0)
    points = coords[nodes] - origin
    extent = points.max(axis=0)
    offsets = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), axis=-1).reshape(-1, 3)
    found_tips, found_nodes = [], []
    for tier in np.unique(level):
        cell = finest * 2.0**tier
        members = tips[level == tier]
        # One empty cell of margin on each side keeps every neighbor key in range.
        dims = np.floor(extent / cell).astype(np.int64) + 3
        keys = np.ravel_multi_index(
            (np.floor(points / cell).astype(np.int64) + 1).T, dims
        )
        scaled = (coords[members] - origin) / cell
        tip_cells = np.floor(scaled).astype(np.int64)
        # Each tip's distance to the lower and upper faces of its grid cell, per axis: a
        # neighboring cell farther than the tip's radius holds no node within it.
        within = (scaled - tip_cells) * cell
        faces = {-1: within, 0: np.zeros_like(within), 1: cell - within}
        tip_cells += 1
        reach = radius[members] ** 2
        # looks: per neighboring cell, the tips that reach it and its key for each of them.
        looks = []
        for offset in offsets:
            gap = sum(faces[o][:, axis] ** 2 for axis, o in enumerate(offset))
            close = np.flatnonzero(gap < reach)
            near = np.ravel_multi_index((tip_cells[close] + offset).T, dims)
            looks.append((close, near))
        # Only the nodes in a cell that some tip looks at matter. A table of these cells' keys,
        # folded to its size, drops most of the other nodes before the sort, and none of these.
        sought = np.zeros(8 * len(nodes), dtype=bool)
        for _, near in looks:
            sought[near % len(sought)] = True
        kept = np.flatnonzero(sought[keys % len(sought)])
        order = kept[np.argsort(keys[kept], kind="stable")]
        # The occupied grid cells, each with its run of the sorted nodes.
        cell_keys, cell_low, cell_counts = np.unique(
            keys[order], return_index=True, return_counts=True
        )
        for close, near in looks:
            at = np.minimum(np.searchsorted(cell_keys, near), len(cell_keys) - 1)
            hit = cell_keys[at] == near
            if not hit.any():
                continue
            counts = cell_counts[at[hit]]
            first = np.cumsum(counts) - counts
            place = np.arange(counts.sum()) - np.repeat(first, counts)
            tip = np.repeat(members[close[hit]], counts)
            node = nodes[order[np.repeat(cell_low[at[hit]], counts) + place]]
            apart = ((coords[tip] - coords[node]) ** 2).sum(axis=1)
            touching = (apart < np.minimum(radius[tip], radius[node]) ** 2) & (
                tip != node
            )
            found_tips.append(tip[touching])
            found_nodes.append(node[touching])
    if not found_tips:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.concatenate(found_tips), np.concatenate(found_nodes)


def _ancestor_tables(parent, root_index, thin):
    """Each node's depth, and per power of two j: its ancestor 2^j steps up (the root beyond it)
    and the smallest of thin over the 2^j nodes from it up to, not including, that ancestor.
    """
    ancestors, thinnest = [parent], [thin]
    steps = (np.arange(len(parent)) != root_index).astype(np.int64)
    while (ancestors[-1] != root_index).any():
        above = ancestors[-1]
        thinnest.append(np.minimum(thinnest[-1], thinnest[-1][above]))
        steps = steps + steps[above]
        ancestors.append(above[above])
    return steps, ancestors, thinnest


def _thinnest_between(depth, ancestors, thinnest, thin, a, b):
    """The smallest of thin over the nodes of the tree path between a and b, and the node where
    that path turns (the nearest one above both), for arrays of pairs."""
    deeper = depth[a] >= depth[b]
    a, b = np.where(deeper, a, b), np.where(deeper, b, a)
    least = np.full(len(a), np.inf)
    # Lift the deeper node to the depth of the other, then both to just below their meeting point.
    lift = depth[a] - depth[b]
    for j in range(len(ancestors)):
        step = np.flatnonzero((lift >> j) & 1)
        if len(step):
            least[step] = np.minimum(least[step], thinnest[j][a[step]])
            a[step] = ancestors[j][a[step]]
    for j in reversed(range(len(ancestors))):
        step = np.flatnonzero(ancestors[j][a] != ancestors[j][b])
        if len(step):
            least[step] = np.minimum(
                least[step], np.minimum(thinnest[j][a[step]], thinnest[j][b[step]])
            )
            a[step], b[step] = ancestors[j][a[step]], ancestors[j][b[step]]
    apart = a != b
    least[apart] = np.minimum(least[apart], np.minimum(thin[a[apart]], thin[b[apart]]))
    top = np.where(apart, ancestors[0][a], a)
    return np.minimum(least, thin[top]), top


def _moved_edges(morphology, edges, tree, root_index, original, parent, ordered):
    """The edges of the tree after its parents changed from original to parent: each parent before
    its children, depth first with each node's children in order, as _oriented_tree_edges.

    Few nodes are above a node whose parent changed, in the old tree or in the new one (dirty).
    Each other node keeps the run of edges below it, which is taken from edges as it is (the
    same [parent, child] lists, not copies).
    """
    count = len(parent)
    dirty = np.zeros(count, dtype=bool)
    dirty[root_index] = True
    marks = memoryview(dirty)
    changed = np.flatnonzero(parent != original).tolist()
    for above in (memoryview(original), memoryview(parent)):
        for node in changed:
            node = above[node]
            while not marks[node]:
                marks[node] = True
                node = above[node]
    # The runs are in this order only if edges came from here (ordered) or the tree was that of
    # the SWC file: one with a detached fragment attached (see _oriented_tree_edges) is not, and
    # all of it is made again.
    as_file = morphology[original, 0] == morphology[:, 6]
    as_file[root_index] = True
    if not (ordered or as_file.all()):
        dirty[:] = True
    heads, parent_list = tree[:, 0], memoryview(parent)
    while True:
        # A node's run: from its first own edge to that of the next node hanging from a dirty one.
        start = np.zeros(count, dtype=np.int64)
        start[heads[::-1]] = np.arange(len(tree))[::-1]
        opens = np.flatnonzero(
            (start[heads] == np.arange(len(tree))) & dirty[parent[heads]]
        )
        stop = np.zeros(count, dtype=np.int64)
        stop[heads[opens]] = np.append(opens[1:], len(tree))
        start, stop = memoryview(start), memoryview(stop)
        children = {}
        for child in np.flatnonzero(dirty[parent]).tolist():
            if child != root_index:
                children.setdefault(parent_list[child], []).append(child)
        ordered_edges, stack = [], [root_index]
        while stack:
            above = stack.pop()
            if marks[above]:
                for child in children.get(above, ()):
                    ordered_edges.append([above, child])
                    stack.append(child)
            else:
                ordered_edges += edges[start[above] : stop[above]]
        # Runs taken from edges in another order than this one give too few or too many edges:
        # all of it is then made again.
        if len(ordered_edges) == len(edges) or dirty.all():
            return ordered_edges
        dirty[:] = True


def _reconnect_branch_ends(
    morphology, edges, root_index, pairs=None, ordered=False, record=None
):
    """Reconnect branches that the skeleton breaks: returns the tree's edges and how many were joined.

    A cell that touches itself (or whose segmentation merges two of its branches) has loops in its
    mesh. The skeleton, a tree, opens each loop somewhere, and sometimes in a thick branch: that
    branch then ends inside its other half, to which the tree links it only by a long detour
    through the thin contact, as if the two were far apart. A branch end (a tip of the tree) is
    joined to a node when their centers are closer than the smaller of their radii, which two
    separate branches cannot be, and the tree path between them passes a node thinner than
    RECONNECT_RATIO times both; that path is cut, so the skeleton stays a tree.
    Repeated until no such end is left.

    The cut detaches a whole twig and does not split one. The detour is the path without the
    two ends' own branches: the nodes from each end up to the first one thinner than
    RECONNECT_RATIO times both ends. The thinnest node of the path lies on a stretch
    of the detour without forks (nodes with a side branch). That stretch ends, each way, at a
    fork or where the detour leaves an end's branch, and the path is cut where it meets the
    nearer of the two, counted in nodes (on a tie, the one toward the first node of the pair,
    the branch end). A thinnest node that is itself a fork is cut from the thinner of its two
    neighbors on the path.

    pairs: (nodes, nodes) to join instead, where the tree path between them passes such a thin
    node: nodes that belong together by other evidence than their distance (see
    _torn_branch_ends and _torn_trunks). ordered: edges are as this function returned them
    after joining, which saves making all of them again. record: a list that gets, for each
    join, the two nodes joined and the two nodes of the edge that was cut.
    """
    count = len(morphology)
    coords, radius = morphology[:, 2:5], morphology[:, 5]
    tree = edge_array(edges)
    # The root is its own parent, which the ancestor tables need.
    original = np.full(count, root_index, dtype=np.int64)
    original[tree[:, 1]] = tree[:, 0]
    if pairs is None:
        is_tip = radius > 0
        is_tip[tree[:, 0]] = False
        is_tip[root_index] = False
        pairs = _touching_nodes(coords, radius, np.flatnonzero(is_tip))
    tips, nodes = pairs
    apart = original[tips] != nodes
    tips, nodes = tips[apart], nodes[apart]
    if not len(tips):
        return edges, 0
    thinner = np.minimum(radius[tips], radius[nodes])
    distance = ((coords[tips] - coords[nodes]) ** 2).sum(axis=1)
    # Only the nodes above a tip or its node matter, and no join changes which these are: the
    # rounds below work on these alone, numbered in order (used: their indices in the skeleton).
    used = np.zeros(count, dtype=bool)
    used[root_index] = True
    marks, above = memoryview(used), memoryview(original)
    for node in np.concatenate((tips, nodes)).tolist():
        while not marks[node]:
            marks[node] = True
            node = above[node]
    used = np.flatnonzero(used)
    number = np.zeros(count, dtype=np.int64)
    number[used] = np.arange(len(used))
    parent, root = number[original[used]], int(number[root_index])
    # A branch end is whole again after one join; a node along a branch can be joined on to more.
    is_end = np.ones(count, dtype=bool)
    is_end[tree[:, 0]] = False
    all_tips = set(number[tips[is_end[tips]]].tolist())
    tips, nodes = number[tips], number[nodes]
    # Nodes without a radius are not thin.
    thin = np.where(radius[used] > 0, radius[used], np.inf)
    # How many edges each node has: a fork has three or more. Kept as the joins are planned.
    links = np.bincount(tree.ravel(), minlength=count)[used]
    # Views that read and write single entries as Python numbers, which the walks below do.
    parent_list, thin_list, links_list = (
        memoryview(parent),
        memoryview(thin),
        memoryview(links),
    )
    pending = np.ones(len(tips), dtype=bool)
    joined = 0
    while True:
        depth, ancestors, thinnest = _ancestor_tables(parent, root, thin)
        candidates = np.flatnonzero(pending)
        least, _ = _thinnest_between(
            depth, ancestors, thinnest, thin, tips[candidates], nodes[candidates]
        )
        broken = least < RECONNECT_RATIO * thinner[candidates]
        candidates, least = candidates[broken], least[broken]
        if not len(candidates):
            break
        # The clearest breaks first (the thinnest node of the path relative to the pair), and of
        # equals the nearest pair (two ends that face each other make the same pair twice: the
        # lower tip first). The result is that of one join at a
        # time, each on the tree the joins before it left; for speed, the joins of a round are
        # all planned on the tree at its start. A join cuts one edge and turns those from its end
        # up to the cut (turned: these edges, by their lower nodes); a path with none of them
        # stays as it is, so its join can be planned with the others. A pair whose path has one
        # waits for the next round, and so does every later pair that it could change or come
        # before: one of the same tip, or with an edge on any path looked at so far (walked).
        ranked = candidates[
            np.lexsort(
                (tips[candidates], distance[candidates], least / thinner[candidates])
            )
        ]
        depth_list = memoryview(depth)
        turned, walked, ended, waiting, joins = set(), set(), set(), set(), []
        for pair in ranked.tolist():
            tip, node = int(tips[pair]), int(nodes[pair])
            if tip in ended:
                continue
            # The path, as its two sides up to where they meet.
            a, b, side_a, side_b = tip, node, [], []
            while a != b:
                if depth_list[a] >= depth_list[b]:
                    side_a.append(a)
                    a = parent_list[a]
                else:
                    side_b.append(b)
                    b = parent_list[b]
            taken = walked if waiting else turned
            blocked = tip in waiting or not (
                taken.isdisjoint(side_a) and taken.isdisjoint(side_b)
            )
            walked.update(side_a)
            walked.update(side_b)
            if blocked:
                waiting.add(tip)
                continue
            # The path from the tip to the node, and the place of its thinnest node.
            path, top = side_a + [a] + side_b[::-1], len(side_a)
            weakest = min(range(len(path)), key=lambda at: thin_list[path[at]])
            # The detour: the path without the two ends' own branches, which are the nodes from
            # each end up to the first one thinner than the limit. Then the stretch without
            # forks around the thinnest node, within the detour: to the nearest fork, or to the
            # node where the detour leaves an end's branch.
            limit = RECONNECT_RATIO * thinner[pair]
            first, last = 0, len(path) - 1
            while thin_list[path[first + 1]] >= limit:
                first += 1
            while thin_list[path[last - 1]] >= limit:
                last -= 1
            low = high = weakest
            while first < low and links_list[path[low]] < 3:
                low -= 1
            while high < last and links_list[path[high]] < 3:
                high += 1
            if low == high:
                # A fork itself: the edge to the thinner of its neighbors on the path.
                cut = min(
                    (at for at in (weakest - 1, weakest) if 0 <= at < len(path) - 1),
                    key=lambda at: max(thin_list[path[at]], thin_list[path[at + 1]]),
                )
            else:
                cut = low if weakest - low <= high - weakest else high - 1
            # The edge cut, by its lower node and the end below it.
            lower, end = (path[cut], tip) if cut < top else (path[cut + 1], node)
            other = node if end == tip else tip
            side = side_a if end == tip else side_b
            turned.update(side[: side.index(lower) + 1])
            for at, change in (
                (lower, -1),
                (parent_list[lower], -1),
                (end, 1),
                (other, 1),
            ):
                links_list[at] += change
            # Joined to another end, that one is whole again too.
            ended.update({tip, node} & all_tips)
            joins.append((end, other, lower))
        for end, other, lower in joins:
            # The part cut off hangs from its end now: the edges from the end up to the cut turn.
            node, above = end, other
            while True:
                up = parent_list[node]
                parent_list[node] = above
                if node == lower:
                    break
                node, above = up, node
            if record is not None:
                record.append(used[[end, other, lower, up]].tolist())
        joined += len(joins)
        pending[np.isin(tips, list(ended))] = False
    if not joined:
        return edges, 0
    moved = original.copy()
    moved[used] = used[parent]
    return (
        _moved_edges(morphology, edges, tree, root_index, original, moved, ordered),
        joined,
    )


def _grid_runs(points, origin, cell):
    """points sorted into grid cells: their order, the number of cells along each axis and the
    points' cell keys in that order. Cells are numbered from one below origin, so that keys stay
    in range for the cells around any point."""
    keys, dims = 0, []
    # By axis: whole columns are much faster than rows of three.
    for along, low in zip(points.T, origin):
        at = np.floor((along - low) / cell).astype(np.int64) + 1
        dims.append(int(at.max()) + 2)
        keys = keys * dims[-1] + at
    order = np.argsort(keys, kind="stable")
    return order, np.array(dims), keys[order]


def _grid_box(grid, origin, cell, center, reach):
    """The points of a _grid_runs grid in the cells of the cube of half side reach around center."""
    order, dims, keys = grid
    low = np.maximum(np.floor((center - reach - origin) / cell).astype(np.int64) + 1, 0)
    high = np.minimum(
        np.floor((center + reach - origin) / cell).astype(np.int64) + 1, dims - 1
    )
    if (high < low).any():
        return order[:0]
    # Cells in a row along the last axis have consecutive keys: one run of points per row.
    rows = np.add.outer(
        np.arange(low[0], high[0] + 1) * dims[1], np.arange(low[1], high[1] + 1)
    )
    rows = rows.ravel() * dims[2]
    first = np.searchsorted(keys, rows + low[2])
    counts = np.searchsorted(keys, rows + high[2], side="right") - first
    place = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return order[np.repeat(first, counts) + place]


def _torn_branch_ends(morphology, edges, root_index, vertices, faces):
    """Branch ends (tips) whose skeleton stops short of the branch they belong to, each with the
    node to join it to: (tips, nodes).

    Such a branch goes on in the mesh beyond its skeleton, into another part of the skeleton. Each
    mesh vertex near a tip belongs to the node whose surface is nearest (distance less radius).
    The tip's own surface is its vertices that mesh edges link to the one nearest the tip, so not
    a patch it would claim on a mesh apart from its own. A seam is where that surface meets, edge
    to edge, the surface of nodes which the tree reaches from the tip only past a node thinner
    than RECONNECT_RATIO times both. The two are one branch if the seam goes around
    the tip's branch: seen from the tip along its branch, it lies in more than half of
    RECONNECT_SECTORS equal sectors. Two branches that touch side by side meet along
    one side only. The tip is paired with the node that has the most of the seam (the nearer of
    equals).

    The mesh shows nothing finer than its triangles (its resolution: their median edge), so only
    tips and nodes at least that thick are looked at, among nodes at least
    RECONNECT_RATIO times that thick; a node across the seam is also at least
    RECONNECT_RATIO times as thick as the tip. Vertices within
    RECONNECT_REACH tip radii of the tip are looked at. A branch that ends pressed
    head-on against another, with the two merged in the mesh, cannot be told from one that runs
    into it; and a torn end is missed where its branch bends before the seam or its last node
    lies off the branch's middle, as the seam is then to one side of the way the tip points.
    """
    coords, radius = morphology[:, 2:5], morphology[:, 5]
    none = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not len(faces):
        return none
    # By axis here and below: whole columns are much faster than rows of three.
    first, second = faces[:, 0], faces[:, 1]
    resolution = float(
        np.median(np.sqrt(sum((x[first] - x[second]) ** 2 for x in vertices.T)))
    )
    tree = edge_array(edges)
    parent = np.full(len(morphology), root_index, dtype=np.int64)
    parent[tree[:, 1]] = tree[:, 0]
    is_tip = radius >= resolution
    is_tip[tree[:, 0]] = False
    is_tip[root_index] = False
    tips = np.flatnonzero(is_tip)
    if not len(tips):
        return none
    thin = np.where(radius > 0, radius, np.inf)
    tables = _ancestor_tables(parent, root_index, thin)
    reach = RECONNECT_REACH * radius[tips]
    # Grids of the mesh vertices and of the nodes thick enough to own surface, to look around
    # each tip.
    origin = np.array([min(x.min(), y.min()) for x, y in zip(vertices.T, coords.T)])
    cell = float(np.median(reach))
    owners = np.flatnonzero(radius >= RECONNECT_RATIO * resolution)
    thickest = float(radius[owners].max())
    vertex_grid = _grid_runs(vertices, origin, cell)
    owner_grid = _grid_runs(coords[owners], origin, cell)
    # The surface around each tip that owns some: its vertices and their nodes.
    surfaces, wanted = [], np.zeros(len(vertices), dtype=bool)
    for tip, farthest in zip(tips.tolist(), reach.tolist()):
        center = coords[tip]
        # The surface around the tip, twice as far as long as the tip's part of it goes on to
        # the rim of what is looked at (less a long mesh edge, about two resolutions): most tips
        # own little beyond their own end.
        around = min(farthest, 2 * (radius[tip] + resolution))
        while True:
            near = _grid_box(vertex_grid, origin, cell, center, around)
            away = ((vertices[near] - center) ** 2).sum(axis=1)
            near, away = near[away < around**2], away[away < around**2]
            keep = np.argsort(near)
            near, away = near[keep], away[keep]
            # The nodes that can own one of these vertices: its surface is then nearer the
            # vertex than the tip's, so the node is within twice this far and its own radius.
            rivals = owners[
                _grid_box(owner_grid, origin, cell, center, 2 * around + thickest)
            ]
            rivals = rivals[
                ((coords[rivals] - center) ** 2).sum(axis=1)
                < (2 * around + radius[rivals]) ** 2
            ]
            if len(near) < 3:
                break
            # Each vertex's node, by rows of vertices so that the distances stay small in memory.
            owner = np.empty(len(near), dtype=np.int64)
            rows = max(1, 2**20 // len(rivals))
            for start in range(0, len(near), rows):
                part = vertices[near[start : start + rows]]
                apart = np.sqrt(
                    sum((part[:, None, k] - coords[rivals, k]) ** 2 for k in range(3))
                )
                owner[start : start + rows] = rivals[
                    np.argmin(apart - radius[rivals], axis=1)
                ]
            own = owner == tip
            if (
                around >= farthest
                or not own.any()
                or away[own].max() < (around - 2 * resolution) ** 2
            ):
                break
            around = min(farthest, 2 * around)
        if len(near) < 3 or not own.any():
            continue
        surfaces.append((tip, around, near, owner))
        wanted[near] = True
    # A grid of the triangles of these surfaces only (by their first corners): few of the mesh's.
    faces = faces[wanted[faces[:, 0]] & wanted[faces[:, 1]] & wanted[faces[:, 2]]]
    if not len(faces):
        return none
    face_grid = _grid_runs(vertices[faces[:, 0]], origin, cell)
    found_tips, found_nodes = [], []
    for tip, around, near, owner in surfaces:
        center = coords[tip]
        # The mesh edges between these vertices, each way.
        triangles = faces[_grid_box(face_grid, origin, cell, center, around)]
        place = np.minimum(np.searchsorted(near, triangles), len(near) - 1)
        place = place[(near[place] == triangles).all(axis=1)]
        ends = np.concatenate([place[:, [0, 1]], place[:, [1, 2]], place[:, [2, 0]]])
        ends = np.concatenate([ends, ends[:, ::-1]])
        # The tip's own surface: its vertices linked, through its vertices, to the nearest one.
        own = owner == tip
        within = ends[own[ends[:, 0]] & own[ends[:, 1]]]
        surface = np.where(own, np.arange(len(near)), -1)
        while True:
            spread = surface.copy()
            np.maximum.at(spread, within[:, 0], surface[within[:, 1]])
            if (spread == surface).all():
                break
            surface = spread
        nearest = np.argmin(
            np.where(own, ((vertices[near] - center) ** 2).sum(axis=1), np.inf)
        )
        own &= surface == surface[nearest]
        # The edges from it to the surface of a node thick enough.
        across = owner[ends[:, 1]]
        seam = (
            own[ends[:, 0]]
            & (across != tip)
            & (radius[across] >= max(resolution, RECONNECT_RATIO * radius[tip]))
        )
        ends, across = ends[seam], across[seam]
        if not len(ends):
            continue
        # Of these nodes, those the tree reaches from the tip only past a thin node.
        others = np.unique(across)
        least, _ = _thinnest_between(
            *tables, thin, np.full(len(others), tip, dtype=np.int64), others
        )
        others = others[
            least < RECONNECT_RATIO * np.minimum(radius[tip], radius[others])
        ]
        kept = np.isin(across, others)
        ends, across = ends[kept], across[kept]
        if not len(ends):
            continue
        # The way the tip's branch runs: from about a radius up it to the tip.
        above = tip
        while above != root_index and (
            ((coords[above] - center) ** 2).sum() < radius[tip] ** 2
        ):
            above = int(parent[above])
        along = center - coords[above]
        if not along.any():
            continue
        along = along / np.linalg.norm(along)
        # The seam's vertices seen along that way, by sector around it.
        side = np.cross(along, np.eye(3)[np.argmin(np.abs(along))])
        side = side / np.linalg.norm(side)
        offsets = vertices[near[np.unique(ends[:, 0])]] - center
        turn = np.arctan2(offsets @ np.cross(along, side), offsets @ side)
        sectors = np.unique(
            np.floor(turn / (2 * np.pi) * RECONNECT_SECTORS).astype(int)
            % RECONNECT_SECTORS
        )
        if 2 * len(sectors) <= RECONNECT_SECTORS:
            continue
        # The node with the most of the seam, the nearer of equals.
        others, share = np.unique(across, return_counts=True)
        apart = ((coords[others] - center) ** 2).sum(axis=1)
        found_tips.append(tip)
        found_nodes.append(int(others[np.lexsort((apart, -share))[0]]))
    return np.asarray(found_tips, dtype=np.int64), np.asarray(
        found_nodes, dtype=np.int64
    )


def _on_trunk(coords, radius, tree, parent, root_index, nodes):
    """Which of nodes lie on a trunk: the run of nodes at least RECONNECT_RATIO times as
    thick as the node, through it up the tree and down its thickest branches, is at least
    TRUNK_RUN of its radii long."""
    thickest = np.full(len(radius), -1, dtype=np.int64)
    by_radius = np.argsort(radius[tree[:, 1]], kind="stable")
    thickest[tree[by_radius, 0]] = tree[by_radius, 1]
    step = np.sqrt(((coords - coords[parent]) ** 2).sum(axis=1))
    above, below, steps, thick = (
        memoryview(parent),
        memoryview(thickest),
        memoryview(step),
        memoryview(np.ascontiguousarray(radius)),
    )
    found = []
    for node in nodes.tolist():
        floor = RECONNECT_RATIO * thick[node]
        left = TRUNK_RUN * thick[node]
        at = node
        while left > 0 and at != root_index and thick[above[at]] >= floor:
            left -= steps[at]
            at = above[at]
        at = node
        while left > 0 and below[at] >= 0 and thick[below[at]] >= floor:
            at = below[at]
            left -= steps[at]
        found.append(left <= 0)
    return np.asarray(found, dtype=bool)


def _torn_trunks(morphology, edges, root_index, vertices, faces):
    """Trunks that the skeleton tears in two away from any branch end, each as a pair of nodes to
    join, one on each side: (nodes, nodes).

    The skeleton of such a trunk leaves it on both sides of the tear into thin side branches, so
    that neither side ends there and _torn_branch_ends does not see it. Two nodes are the sides of
    a tear when both lie on a trunk (see _on_trunk) at least twice as thick as the mesh resolution
    (the median edge of its triangles), their centers are closer than TRUNK_REACH radii
    of the thinner, the tree links them only past a node thinner than RECONNECT_RATIO
    times both, by a path more than TRUNK_DETOUR times as long as that (a short one is
    a trunk pinched at one node, not torn), and the mesh shows one trunk between them. For that,
    each mesh vertex around them belongs to the node whose surface is nearest; the seam is where
    the surface of nodes on one side (those the tree reaches from its node past no such thin
    node) meets, edge to edge, that of the other side. On one trunk the seam goes around the line between the two nodes: it lies
    in more than half of RECONNECT_SECTORS equal sectors around it, at a distance from
    it (the median over its vertices) of at least RECONNECT_RATIO radii of the thinner
    node. Two trunks that touch side by side meet in a small patch on that line. Of each two
    sides only the nearest two such nodes are looked at, and paired if the mesh shows this. Only
    nodes at least RECONNECT_RATIO times as thick as the mesh resolution own surface,
    and a node that the tree reaches from both of the two nodes past no thin node is on neither
    side.

    Terminals as thick as a trunk touch their neighbors in the same way and are separate; they are
    told from trunks by their length only. Two trunks merged over their whole width, by the cell
    or by its segmentation, cannot be told from one that is torn.
    """
    coords, radius = morphology[:, 2:5], morphology[:, 5]
    none = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not len(faces):
        return none
    first, second = faces[:, 0], faces[:, 1]
    resolution = float(
        np.median(np.sqrt(sum((x[first] - x[second]) ** 2 for x in vertices.T)))
    )
    thick = np.flatnonzero(radius >= 2 * resolution)
    if len(thick) < 2:
        return none
    a, b = _touching_nodes(
        coords[thick], TRUNK_REACH * radius[thick], np.arange(len(thick))
    )
    a, b = thick[a[a < b]], thick[b[a < b]]
    tree = edge_array(edges)
    parent = np.full(len(morphology), root_index, dtype=np.int64)
    parent[tree[:, 1]] = tree[:, 0]
    thin = np.where(radius > 0, radius, np.inf)
    tables = _ancestor_tables(parent, root_index, thin)

    def apart(a, b):
        # Whether the tree links each pair only past a thin node.
        least, _ = _thinnest_between(*tables, thin, a, b)
        return least < RECONNECT_RATIO * np.minimum(radius[a], radius[b])

    # Each node's distance from the root along the tree, summed over twice as many steps each time.
    along = np.sqrt(((coords - coords[parent]) ** 2).sum(axis=1))
    for above in tables[1]:
        along = along + along[above]
    least, top = _thinnest_between(*tables, thin, a, b)
    thinner = np.minimum(radius[a], radius[b])
    torn = (least < RECONNECT_RATIO * thinner) & (
        along[a] + along[b] - 2 * along[top] > TRUNK_DETOUR * TRUNK_REACH * thinner
    )
    a, b = a[torn], b[torn]
    ends = np.unique(np.concatenate((a, b)))
    trunk = np.zeros(len(radius), dtype=bool)
    trunk[ends] = _on_trunk(coords, radius, tree, parent, root_index, ends)
    a, b = a[trunk[a] & trunk[b]], b[trunk[a] & trunk[b]]
    if not len(a):
        return none
    nearest = np.argsort(((coords[a] - coords[b]) ** 2).sum(axis=1), kind="stable")
    a, b = a[nearest], b[nearest]
    seam_between = _mesh_seams(morphology, vertices, faces, resolution)
    found_a, found_b = [], []
    left = np.arange(len(a))
    while len(left):
        # The nearest pair left, which stands for all pairs of the same two sides.
        one, other = int(a[left[0]]), int(b[left[0]])
        rest_a, rest_b = a[left[1:]], b[left[1:]]
        ones, others = np.full(len(rest_a), one), np.full(len(rest_a), other)
        left = left[1:][
            (apart(rest_a, ones) | apart(rest_b, others))
            & (apart(rest_a, others) | apart(rest_b, ones))
        ]
        line = coords[other] - coords[one]
        gap = float(np.linalg.norm(line))
        if not gap:
            continue
        line, center = line / gap, (coords[one] + coords[other]) / 2
        seam, _ = seam_between(one, other, apart)
        if not len(seam):
            continue
        # The seam seen along the line between the two nodes: how far around it, and how far off.
        offsets = vertices[seam] - center
        across = offsets - np.outer(offsets @ line, line)
        flat = np.cross(line, np.eye(3)[np.argmin(np.abs(line))])
        flat = flat / np.linalg.norm(flat)
        turn = np.arctan2(across @ np.cross(line, flat), across @ flat)
        sectors = np.unique(
            np.floor(turn / (2 * np.pi) * RECONNECT_SECTORS).astype(int)
            % RECONNECT_SECTORS
        )
        off = float(np.median(np.sqrt((across**2).sum(axis=1))))
        if 2 * len(sectors) > RECONNECT_SECTORS and off >= RECONNECT_RATIO * min(
            radius[one], radius[other]
        ):
            found_a.append(one)
            found_b.append(other)
    return np.asarray(found_a, dtype=np.int64), np.asarray(found_b, dtype=np.int64)


def _mesh_seams(morphology, vertices, faces, resolution):
    """A function that gives the seam between the sides of two nodes on the mesh: its vertices
    and the number of mesh edges across it.

    Each mesh vertex around the two nodes (within half their distance and two radii of the
    thicker) belongs to the node whose surface is nearest, among the nodes at least
    RECONNECT_RATIO times as thick as the mesh resolution. A node is on the side of
    one of the two if apart (true for pairs that the tree links only past a thin node) is false
    for them, and on neither side if it is with both. The seam is the mesh edges from a vertex
    of one side to a vertex of the other.
    """
    coords, radius = morphology[:, 2:5], morphology[:, 5]
    origin = np.array([min(x.min(), y.min()) for x, y in zip(vertices.T, coords.T)])
    owners = np.flatnonzero(radius >= RECONNECT_RATIO * resolution)
    thickest = float(radius[owners].max()) if len(owners) else 0.0
    cell = 8 * resolution
    vertex_grid = _grid_runs(vertices, origin, cell)
    owner_grid = _grid_runs(coords[owners], origin, cell)
    face_grid = _grid_runs(vertices[faces[:, 0]], origin, cell)
    nothing = np.empty(0, dtype=np.int64), 0

    def seam_between(one, other, apart):
        center = (coords[one] + coords[other]) / 2
        reach = float(np.linalg.norm(coords[other] - coords[one])) / 2
        reach += 2 * max(radius[one], radius[other])
        near = _grid_box(vertex_grid, origin, cell, center, reach)
        near = np.sort(near[((vertices[near] - center) ** 2).sum(axis=1) < reach**2])
        rivals = owners[
            _grid_box(owner_grid, origin, cell, center, 2 * reach + thickest)
        ]
        if len(near) < 3 or not len(rivals):
            return nothing
        # Each vertex's node, by rows of vertices so that the distances stay small in memory.
        owner = np.empty(len(near), dtype=np.int64)
        rows = max(1, 2**20 // len(rivals))
        for start in range(0, len(near), rows):
            part = vertices[near[start : start + rows]]
            away = np.sqrt(
                sum((part[:, None, k] - coords[rivals, k]) ** 2 for k in range(3))
            )
            owner[start : start + rows] = rivals[
                np.argmin(away - radius[rivals], axis=1)
            ]
        # The side of each vertex: 1 and 2 for the two nodes' sides, 0 for neither (or both).
        nodes, place = np.unique(owner, return_inverse=True)
        with_one = ~apart(nodes, np.full(len(nodes), one))
        with_other = ~apart(nodes, np.full(len(nodes), other))
        side = (with_one & ~with_other)[place] + 2 * (with_other & ~with_one)[place]
        # The mesh edges between these vertices, and of them those from one side to the other.
        triangles = faces[_grid_box(face_grid, origin, cell, center, reach)]
        place = np.minimum(np.searchsorted(near, triangles), len(near) - 1)
        place = place[(near[place] == triangles).all(axis=1)]
        ends = np.concatenate([place[:, [0, 1]], place[:, [1, 2]], place[:, [2, 0]]])
        ends = ends[side[ends[:, 0]] * side[ends[:, 1]] == 2]
        if not len(ends):
            return nothing
        # An edge between two triangles comes twice, once from each.
        across = len(np.unique(np.sort(ends, axis=1), axis=0))
        return near[np.unique(ends)], across

    return seam_between


def _join_cut_branches(
    morphology, edges, root_index, vertices, faces, ordered, record=None
):
    """Join branches that the skeleton cuts on the way from the soma: returns the tree's edges
    and how many were joined.

    A current injected at the soma spreads along the branches. Where the skeleton cuts a branch,
    the part beyond the cut gets it only by a detour, and the two sides of the cut, next to each
    other on the mesh, differ much in voltage. Two nodes are the sides of a cut when their
    centers are closer than TRUNK_REACH radii of the thinner plus one mesh edge (the
    mesh resolution), the tree links them only past a node thinner than
    RECONNECT_RATIO times both, their steady voltages for that current differ by more
    than a factor of CUT_VOLTAGE_STEP, and the mesh joins their sides over the width
    of a branch: the mesh edges across the seam between them (see _mesh_seams) are at least
    CUT_WIDTH times those of a ring around the thinner node (two edges per vertex, a
    resolution apart). Two branches that touch side by side meet in fewer. Of the cut with the
    largest step, the nearest two such nodes are joined (see _reconnect_branch_ends), the
    voltages are found again, and so on until no such pair is left.

    Only nodes at least RECONNECT_RATIO times as thick as the mesh resolution are
    looked at. A cut far from the soma, where little of the current arrives on either side, is
    not seen; two branches merged over their whole width, one of them much nearer the soma along
    the tree, look like a cut. Without a soma node the current goes in at the thickest node (see
    injection_compartment). record: see _reconnect_branch_ends.
    """
    coords, radius = morphology[:, 2:5], morphology[:, 5]
    if not len(faces):
        return edges, 0
    first, second = faces[:, 0], faces[:, 1]
    resolution = float(
        np.median(np.sqrt(sum((x[first] - x[second]) ** 2 for x in vertices.T)))
    )
    seen = np.flatnonzero(radius >= RECONNECT_RATIO * resolution)
    if len(seen) < 2:
        return edges, 0
    # The pairs of nodes near enough, once: joins do not move nodes.
    a, b = _touching_nodes(
        coords[seen],
        TRUNK_REACH * radius[seen] + resolution,
        np.arange(len(seen)),
    )
    a, b = seen[a[a < b]], seen[b[a < b]]
    distance = ((coords[a] - coords[b]) ** 2).sum(axis=1)
    seam_between = _mesh_seams(morphology, vertices, faces, resolution)
    thin = np.where(radius > 0, radius, np.inf)
    injection = np.zeros(len(radius))
    injection[injection_compartment(morphology)] = 1
    # Whether the mesh joins two nodes' sides over the width of a branch, by pair, as first
    # found: joins elsewhere are taken not to change it.
    wide = {}
    joined = 0
    while True:
        tree = edge_array(edges)
        parent = np.full(len(morphology), root_index, dtype=np.int64)
        parent[tree[:, 1]] = tree[:, 0]
        tables = _ancestor_tables(parent, root_index, thin)

        def apart(a, b):
            # Whether the tree links each pair only past a thin node.
            least, _ = _thinnest_between(*tables, thin, a, b)
            return least < RECONNECT_RATIO * np.minimum(radius[a], radius[b])

        edge_g, gleak, _ = passive_properties(morphology, coords, edges, root_index)
        voltage = steady_state(edges, root_index, injection, edge_g, gleak, 1.0)
        low = np.maximum(np.minimum(voltage[a], voltage[b]), 1e-300)
        step = np.maximum(voltage[a], voltage[b]) / low
        cut = np.flatnonzero(step > CUT_VOLTAGE_STEP)
        cut = cut[apart(a[cut], b[cut])]
        left = cut[np.argsort(-step[cut], kind="stable")]
        pair = None
        while len(left) and pair is None:
            # The pair with the largest step and the other pairs of the same two sides: of
            # these, the nearest two nodes stand for the cut.
            one, other = int(a[left[0]]), int(b[left[0]])
            rest_a, rest_b = a[left[1:]], b[left[1:]]
            ones, others = np.full(len(rest_a), one), np.full(len(rest_a), other)
            others_cut = (apart(rest_a, ones) | apart(rest_b, others)) & (
                apart(rest_a, others) | apart(rest_b, ones)
            )
            same = np.append(left[1:][~others_cut], left[0])
            left = left[1:][others_cut]
            nearest = same[np.argmin(distance[same])]
            one, other = int(a[nearest]), int(b[nearest])
            if (one, other) not in wide:
                _, across = seam_between(one, other, apart)
                ring = 2 * 2 * np.pi * min(radius[one], radius[other]) / resolution
                wide[one, other] = across >= CUT_WIDTH * max(ring, 1.0)
            if wide[one, other]:
                pair = one, other
        if pair is None:
            return edges, joined
        edges, made = _reconnect_branch_ends(
            morphology,
            edges,
            root_index,
            (np.array([pair[0]]), np.array([pair[1]])),
            ordered=ordered,
            record=record,
        )
        # A pair is joined once: not again if a later join's cut parts it.
        wide[pair] = False
        ordered = ordered or made > 0
        joined += made


def _mesh_arrays(mesh):
    """The vertices (float64) and triangles (int64) of a mesh as _packed_mesh packs it."""
    data = gzip.decompress(mesh)
    count = int(np.frombuffer(data, dtype="<u4", count=1)[0])
    vertices = np.frombuffer(data, dtype="<f4", count=3 * count, offset=4)
    faces = np.frombuffer(data, dtype="<u4", offset=4 + 12 * count)
    return vertices.reshape(-1, 3).astype(float), faces.reshape(-1, 3).astype(np.int64)


# The steps of the repair, by what tells that two nodes belong together, in the order they run.
REPAIR_STEPS = (
    "a branch end inside another branch",
    "a branch end whose branch goes on in the mesh",
    "a trunk torn where no branch ends",
    "a branch cut on the way from the soma",
)


def make_repaired_skeleton(dataset, version, cell_id):
    """The cell's SWC skeleton with its broken branches reconnected; how many were, those whose
    ends touch (see _reconnect_branch_ends) and those that go on in the mesh (_torn_branch_ends,
    _torn_trunks and _join_cut_branches; none where the cell's mesh cannot be loaded); and each
    repair: its step (the place in REPAIR_STEPS), the two nodes joined and the two
    nodes of the edge that was cut."""
    morphology, edges, root_index = _skeleton_for_url(
        *_swc_skeleton_source(dataset, version, cell_id)
    )
    # The repairs of each step, as _reconnect_branch_ends records them.
    steps = [[] for _ in REPAIR_STEPS]

    def repaired(gap):
        repairs = [(step, *nodes) for step, made in enumerate(steps) for nodes in made]
        return (morphology, edges, root_index), (len(steps[0]), gap), repairs

    edges, touching = _reconnect_branch_ends(
        morphology, edges, root_index, record=steps[0]
    )
    try:
        mesh = cell_mesh(dataset, version, cell_id, MAX_MESH_VERTICES)
    except (FileNotFoundError, ValueError):
        # No mesh for this cell. Other failures (e.g. of the download) are passed on, so that
        # they are not kept as a repair without this step.
        return repaired(0)
    mesh = _mesh_arrays(mesh)
    edges, torn = _reconnect_branch_ends(
        morphology,
        edges,
        root_index,
        _torn_branch_ends(morphology, edges, root_index, *mesh),
        ordered=touching > 0,
        record=steps[1],
    )
    edges, trunks = _reconnect_branch_ends(
        morphology,
        edges,
        root_index,
        _torn_trunks(morphology, edges, root_index, *mesh),
        ordered=touching + torn > 0,
        record=steps[2],
    )
    edges, cuts = _join_cut_branches(
        morphology,
        edges,
        root_index,
        *mesh,
        ordered=touching + torn + trunks > 0,
        record=steps[3],
    )
    return repaired(torn + trunks + cuts)


def _unpacked_repaired_skeleton(packed):
    with np.load(io.BytesIO(packed)) as arrays:
        morphology = arrays["morphology"]
        morphology.flags.writeable = False
        return (
            (morphology, arrays["edges"].tolist(), int(arrays["root_index"])),
            tuple(arrays["joins"].tolist()),
            [tuple(repair) for repair in arrays["repairs"].tolist()],
        )


@lru_cache(maxsize=4)
def repaired_skeleton(dataset, version, cell_id):
    """make_repaired_skeleton, read where it was made ahead."""
    made_ahead = _made_ahead(made_ahead_skeleton_path(dataset, version, cell_id))
    if made_ahead:
        return _unpacked_repaired_skeleton(made_ahead)
    return make_repaired_skeleton(dataset, version, cell_id)


def _swc_skeleton_source(dataset, version, cell_id):
    nm_per_unit = (
        DATASET_VOXEL_SIZE_NM[dataset][0] if dataset in SWC_VOXEL_UNIT_DATASETS else 1
    )
    return url_for_skeleton(dataset, version, cell_id), nm_per_unit


def cell_skeleton(dataset, version, cell_id, skeleton=None):
    """The cell's skeleton (SWC rows in micrometers, tree edges, root): the dataset's SWC file, or that
    with its broken branches reconnected (skeleton REPAIRED_SKELETON)."""
    if skeleton == REPAIRED_SKELETON:
        return repaired_skeleton(dataset, version, cell_id)[0]
    return _skeleton_for_url(*_swc_skeleton_source(dataset, version, cell_id))
