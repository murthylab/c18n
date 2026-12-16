"""The data of the study: neuron tables kept in data/, and what is read from public storage.

Skeletons, meshes and synapse positions of single cells are downloaded when a cell is measured, from the storage
of Codex (FlyWire, FAFB) and of the male optic lobe dataset. Nothing needs an account.
"""

import csv
import gzip
import io
import os
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Neuron tables and the brain outline (in the repository).
DATA = f"{ROOT}/data"
# Measures of every cell of the study, one line per cell (in the repository; see samples.kept).
RESULTS = f"{ROOT}/results"
# Skeletons and synapses of the cells drawn in the figures (downloaded).
CACHE = f"{ROOT}/cache"

# The female brain (FlyWire, Dorkenwald et al. 2024) and the male optic lobe (Nern et al. 2025).
FAFB_DATASET = "fafb"
MAOL_DATASET = "maol"
VERSIONS = {FAFB_DATASET: "783", MAOL_DATASET: "1.1"}
DATASET_VOXEL_SIZE_NM = {FAFB_DATASET: (4, 4, 40), MAOL_DATASET: (8, 8, 8)}

GCS_BASE_URL = "https://storage.googleapis.com"
FLYWIRE_DATA_BUCKET = "flywire-data"
LAYERS_URL = f"{GCS_BASE_URL}/fly-meshes/fafb_optic_lobe_layers_grid.npz"

_NUMBERS = ("input_synapses", "output_synapses", "length_nm", "area_nm", "volume_nm")


def fetch(url, attempts=3):
    """The content of a public file; None where there is none."""
    for attempt in range(attempts):
        try:
            with requests.get(url, timeout=60) as response:
                if response.status_code in (403, 404):
                    return None
                response.raise_for_status()
                return response.content
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)


@lru_cache(maxsize=None)
def neurons(dataset):
    """The neurons of a dataset as Codex lists them, by cell ID: "type" ("" if untyped) and the numbers of input
    and output synapses; for FAFB also "super_class", "side" (of the cell body), "ol_intrinsic" (the optic lobe
    that the cell is intrinsic to, "" if none), cable length (nm), surface area (nm²) and volume (nm³).
    """
    path = f"{DATA}/{dataset}_{VERSIONS[dataset]}_neurons.csv.gz"
    with gzip.open(path, "rt", newline="") as file:
        return {
            int(row.pop("root_id")): {
                key: int(value) if key in _NUMBERS else value
                for key, value in row.items()
            }
            for row in csv.DictReader(file)
        }


@lru_cache(maxsize=None)
def type_names():
    """Names of the FlyWire cell types in the male datasets of Janelia (Nern et al. 2025), from the name mapping
    of Codex: {FlyWire name: {"targets": Janelia names, "collision": the FlyWire name is also the Janelia name of
    another type, "multiple": several types on either side}}. Types without a counterpart are left out.
    """
    with open(f"{DATA}/type_names.csv", newline="") as file:
        return {
            row["flywire"]: {
                "targets": tuple(row["janelia"].split("/")),
                "collision": row["collision"] == "1",
                "multiple": row["multiple"] == "1",
            }
            for row in csv.DictReader(file)
        }


def url_for_skeleton(dataset, version, cell_id):
    if dataset == MAOL_DATASET:
        return f"{GCS_BASE_URL}/flyem-optic-lobe/v{version}/segmentation/skeletons-swc/{cell_id}.swc"
    return f"{GCS_BASE_URL}/{FLYWIRE_DATA_BUCKET}/codex/skeletons/{dataset}/lod1/{cell_id}.swc"


def segmentation_layer_source(dataset, version):
    # The segmentation whose meshes are read (Neuroglancer precomputed).
    if dataset == MAOL_DATASET:
        return f"precomputed://gs://flyem-optic-lobe/v{version}/segmentation"
    return f"precomputed://gs://flywire_v141_m{version}"


def load_synapse_positions(dataset, version, cell_id, direction):
    """Positions (voxels) of the input ("in") or output ("out") synapses of a cell, by partner cell ID, in the
    order of the file; {} where the cell has no synapse file. As in Codex, the synapses are those of cell pairs
    connected by at least 5 synapses in FAFB, and each output synapse is listed once per partner.
    """
    content = fetch(
        f"{GCS_BASE_URL}/{FLYWIRE_DATA_BUCKET}/codex/synapses/{dataset}/{version}/with_partners/"
        f"{cell_id}_{direction}.csv.gz"
    )
    by_partner = defaultdict(list)
    if content:
        with gzip.open(io.BytesIO(content), "rt", newline="") as file:
            for row in csv.reader(file):
                by_partner[int(row[0])].append([int(value) for value in row[1:]])
    return dict(by_partner)


# Optic lobe layers of FAFB: per neuropil, a depth and an inside distance on a grid of 2 µm voxels, and the
# layer boundaries. A point is in layer k when its interpolated inside distance is positive and its interpolated
# depth lies between boundaries k - 1 and k (the first and last layers are open-ended).
LAYER_NAMES = {
    "ME": [f"M{i}" for i in range(1, 11)],
    "LO": ["LO1", "LO2", "LO3", "LO4", "LO5A", "LO5B", "LO6"],
    "LOP": ["LOP1", "LOP2", "LOP3", "LOP4"],
}


@lru_cache(maxsize=None)
def _layer_grid():
    return dict(np.load(io.BytesIO(fetch(LAYERS_URL))))


def _interpolate(values, dims, coords):
    # Trilinear interpolation of grid values (x varying fastest) at fractional grid coordinates.
    base = np.floor(coords).astype(int)
    frac = coords - base
    result = np.zeros(len(coords))
    for corner in np.ndindex(2, 2, 2):
        index = base + corner
        weight = np.prod(np.where(corner, frac, 1 - frac), axis=1)
        flat = index[:, 0] + dims[0] * (index[:, 1] + dims[1] * index[:, 2])
        result += weight * values[flat].astype(float)
    return result


def layer_names(points_nm):
    """Optic lobe layer of each point of FAFB (e.g. "M3 (R)"), or "" outside the medulla, lobula and lobula
    plate."""
    grid = _layer_grid()
    points = np.asarray(points_nm, dtype=float).reshape(-1, 3)
    names = np.full(len(points), "", dtype=object)
    for region, layers_of_region in LAYER_NAMES.items():
        for side in "RL":
            neuropil = f"{region}_{side}"
            dims = grid[f"{neuropil}_dims"]
            coords = (points - grid[f"{neuropil}_origin"]) / grid["voxel_nm"]
            within = np.flatnonzero(np.all((coords >= 0) & (coords < dims - 1), axis=1))
            inside = (
                _interpolate(grid[f"{neuropil}_inside_um"], dims, coords[within]) > 0
            )
            within = within[inside]
            depth = _interpolate(grid[f"{neuropil}_depth"], dims, coords[within])
            layers = np.searchsorted(grid[f"{neuropil}_bounds"], depth)
            names[within] = [f"{layers_of_region[k]} ({side})" for k in layers]
    return names
