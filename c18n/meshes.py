"""Cell meshes, read from the public Neuroglancer mesh formats of the datasets."""

import gzip
import json
import struct
from functools import lru_cache
from urllib.parse import urljoin

import DracoPy
import mmh3
import numpy as np
import requests

# Finest level kept within this Draco size; about 4 MB is one million vertices.
MAX_DRACO_BYTES = 4_000_000


def _read(session, url, start=None, end=None):
    headers = {}
    if start is not None:
        if start < 0 or end < start:
            raise ValueError("Invalid mesh byte range")
        if start == end:
            return b""
        headers = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
    with session.get(url, headers=headers, timeout=(10, 60), stream=True) as response:
        response.raise_for_status()
        if start is not None:
            # Never download an entire shard when a server ignores Range.
            expected = f"bytes {start}-{end - 1}/"
            if response.status_code != 206 or not response.headers.get(
                "Content-Range", ""
            ).startswith(expected):
                raise ValueError("Mesh server returned an unexpected byte range")
        binary = response.content
    if start is not None and len(binary) != end - start:
        raise ValueError("Truncated mesh byte range")
    return binary


@lru_cache(maxsize=32)
def _mesh_info(source):
    root = (
        source.removeprefix("precomputed://")
        .replace("gs://", "https://storage.googleapis.com/", 1)
        .rstrip("/")
    )
    with requests.Session() as session:
        volume_info = json.loads(_read(session, root + "/info"))
        root = urljoin(root + "/", volume_info["mesh"]).rstrip("/")
        try:
            info = json.loads(_read(session, root + "/info"))
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
            # A missing mesh info file denotes the legacy format.
            info = {"@type": "neuroglancer_legacy_mesh"}
    return root, info


def _decompress(binary, encoding):
    if encoding == "gzip":
        return gzip.decompress(binary)
    if encoding != "raw":
        raise ValueError(f"Unsupported mesh encoding: {encoding}")
    return binary


def _sharded_manifest(session, root, spec, cell_id):
    if spec["@type"] != "neuroglancer_uint64_sharded_v1":
        raise ValueError("Unsupported mesh sharding format")
    key = cell_id >> spec["preshift_bits"]
    if spec["hash"] == "murmurhash3_x86_128":
        key = mmh3.hash64(struct.pack("<Q", key), x64arch=False, signed=False)[0]
    elif spec["hash"] != "identity":
        raise ValueError("Unsupported mesh shard hash")
    mini_bits, shard_bits = spec["minishard_bits"], spec["shard_bits"]
    mini = key & ((1 << mini_bits) - 1)
    shard = (key >> mini_bits) & ((1 << shard_bits) - 1)
    url = f"{root}/{shard:0{(shard_bits + 3) // 4}x}.shard"
    index_end = 16 * (1 << mini_bits)
    start, end = struct.unpack("<QQ", _read(session, url, mini * 16, (mini + 1) * 16))
    binary = (
        _decompress(
            _read(session, url, index_end + start, index_end + end),
            spec.get("minishard_index_encoding", "raw"),
        )
        if start != end
        else b""
    )
    if len(binary) % 24:
        raise ValueError("Invalid mesh minishard index")
    index = np.frombuffer(binary, dtype="<u8").reshape(3, -1)
    ids = np.cumsum(index[0])
    matches = np.flatnonzero(ids == cell_id)
    if not len(matches):
        raise ValueError("Cell mesh is unavailable")
    entry = int(matches[0])
    offset = index_end + int(index[1, : entry + 1].sum()) + int(index[2, :entry].sum())
    size = int(index[2, entry])
    manifest = _decompress(
        _read(session, url, offset, offset + size), spec.get("data_encoding", "raw")
    )
    return manifest, url, offset


def _manifest(binary):
    # Layout: https://github.com/google/neuroglancer/blob/master/src/datasource/precomputed/meshes.md
    if len(binary) < 28:
        raise ValueError("Truncated mesh manifest")
    chunk_shape, origin = np.frombuffer(binary, dtype="<f4", count=6).reshape(2, 3)
    levels = struct.unpack_from("<I", binary, 24)[0]
    if not levels or len(binary) < 28 + levels * 20:
        raise ValueError("Invalid mesh level count")
    offsets = np.frombuffer(
        binary, dtype="<f4", count=levels * 3, offset=28 + levels * 4
    )
    offsets = offsets.reshape(levels, 3)
    counts = np.frombuffer(binary, dtype="<u4", count=levels, offset=28 + levels * 16)
    cursor = 28 + levels * 20
    if len(binary) != cursor + int(counts.sum()) * 16:
        raise ValueError("Invalid mesh manifest length")
    positions, sizes = [], []
    for count in map(int, counts):
        positions.append(
            np.frombuffer(binary, dtype="<u4", count=count * 3, offset=cursor)
            .reshape(3, count)
            .T
        )
        cursor += count * 12
        sizes.append(np.frombuffer(binary, dtype="<u4", count=count, offset=cursor))
        cursor += count * 4
    return chunk_shape, origin, offsets, positions, sizes


def _multires_levels(session, root, info, cell_id):
    """Where a cell's fragments are: the file, and for each level (finest first) the grid
    positions, sizes and first byte of its fragments, with the manifest's geometry."""
    if "sharding" in info:
        binary, url, manifest_start = _sharded_manifest(
            session, root, info["sharding"], cell_id
        )
    else:
        binary = _read(session, f"{root}/{cell_id}.index")
        url, manifest_start = f"{root}/{cell_id}", None
    shape, origin, offsets, positions, sizes = _manifest(binary)
    totals = [int(size.sum()) for size in sizes]
    # The fragments of all levels are stored back to back, in a shard right before the manifest.
    start = 0 if manifest_start is None else manifest_start - sum(totals)
    starts = [start + sum(totals[:lod]) for lod in range(len(totals))]
    return url, shape, origin, offsets, positions, sizes, starts


# One session keeps the connections to the mesh storage open from one request to the next.
_SESSION = requests.Session()


@lru_cache(maxsize=64)
def _cell_levels(source, cell_id):
    # Kept from one read of a cell's mesh to the next.
    root, info = _mesh_info(source)
    return _multires_levels(_SESSION, root, info, cell_id)


def _level_within(sizes, max_draco_bytes):
    # The finest stored level within the budget, else the coarsest.
    totals = [int(size.sum()) for size in sizes]
    return next(
        (i for i, total in enumerate(totals) if total <= max_draco_bytes),
        len(totals) - 1,
    )


def _multires_mesh(session, source, info, cell_id, max_draco_bytes):
    url, shape, origin, offsets, positions, sizes, starts = _cell_levels(
        source, cell_id
    )
    totals = [int(size.sum()) for size in sizes]
    lod = _level_within(sizes, max_draco_bytes)
    binary = _read(session, url, starts[lod], starts[lod] + totals[lod])
    transform = np.asarray(info["transform"], dtype=np.float64).reshape(3, 4)
    quantization = (1 << info["vertex_quantization_bits"]) - 1
    cursor = 0
    for position, size in zip(positions[lod], map(int, sizes[lod])):
        if not size:
            continue
        mesh = DracoPy.decode(binary[cursor : cursor + size])
        cursor += size
        vertices = (
            origin
            + offsets[lod]
            + shape
            * (2**lod)
            * (position + mesh.points.astype(np.float32) / float(quantization))
        )
        vertices = vertices @ transform[:, :3].T + transform[:, 3]
        yield vertices, mesh.faces


def _legacy_mesh(session, root, cell_id):
    manifest = json.loads(_read(session, f"{root}/{cell_id}:0"))
    for fragment in manifest["fragments"]:
        binary = _read(session, urljoin(root + "/", fragment))
        if len(binary) < 4:
            raise ValueError("Truncated mesh fragment")
        count = struct.unpack_from("<I", binary)[0]
        face_offset = 4 + count * 12
        if len(binary) < face_offset or (len(binary) - face_offset) % 12:
            raise ValueError("Invalid mesh fragment length")
        vertices = np.frombuffer(
            binary, dtype="<f4", count=count * 3, offset=4
        ).reshape(-1, 3)
        faces = np.frombuffer(binary, dtype="<u4", offset=face_offset).reshape(-1, 3)
        yield vertices, faces


def load_mesh(source, cell_id, max_draco_bytes=None):
    """Return all vertices (in nanometers) and triangles at the finest LOD within budget."""
    if max_draco_bytes is None:
        max_draco_bytes = MAX_DRACO_BYTES
    root, info = _mesh_info(source)
    kind = info["@type"]
    if kind == "neuroglancer_multilod_draco":
        fragments = _multires_mesh(_SESSION, source, info, cell_id, max_draco_bytes)
    elif kind == "neuroglancer_legacy_mesh":
        fragments = _legacy_mesh(_SESSION, root, cell_id)
    else:
        raise ValueError(f"Unsupported mesh format: {kind}")
    vertices, faces, count = [], [], 0
    for points, triangles in fragments:
        if triangles.size and triangles.max() >= len(points):
            raise ValueError("Mesh triangle references an invalid vertex")
        vertices.append(np.asarray(points, dtype=np.float32))
        faces.append(np.asarray(triangles, dtype=np.uint32) + count)
        count += len(points)
    if not count or not any(len(f) for f in faces):
        raise ValueError("Cell mesh is empty")
    vertices, faces = np.concatenate(vertices), np.concatenate(faces)
    if kind == "neuroglancer_legacy_mesh":
        # Fuse shared fragment boundaries.
        vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
        faces = np.unique(inverse[faces], axis=0).astype(np.uint32)
    return vertices, faces
