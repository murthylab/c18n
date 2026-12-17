# Electrotonic structure and synapse arrangement across *Drosophila* visual neurons

Code, data tables and results of the paper by Arie Matsliah and Alexander Borst.

Manuscript: https://codex.flywire.ai/research/project/compartmentalization_paper_biorxiv

A passive cable model is put on the skeleton of a neuron from an electron microscopy connectome. From it and from
the positions of the cell's input and output synapses come the measures of the paper: the compartmentalization κ, the
input–output voltage loss Λ, the multi-output share, the segregation index, the relative minimum cut and the mixing
length. The study measures 2,858 cells of the female brain (FlyWire, FAFB v783) and 618 cells of the male optic
lobe (v1.1). The model is the one of the [Neuron Biophysics applet](https://codex.flywire.ai/app/neuron_biophysics)
of Codex.

## Run

Python 3.11.

```bash
pip install -r requirements.txt
```

```bash
python -m c18n
```

This writes the statistics, tables and figures of the paper to `output/`:

| File | Content |
|---|---|
| `figure1.svg` … `figure5.svg`, `figureS1.svg` … `figureS6.svg` | The figures. Figure 3 is `figure3_top.svg` above `figure3_bottom.svg`. |
| `cells_right.csv`, `cells_left.csv`, `cells_brain.csv`, `cells_giant.csv` | One row per measured cell: the optic lobe intrinsic types of each side, the whole-brain sample, and the giant cell types. |
| `types_right.csv`, `types_left.csv`, `types_giant.csv`, `types_controls.csv` | Type medians of the same tables, and of the projection neurons with voltage imaging. |
| `findings.json` | The statistics of the paper. |

It takes about two minutes, because the measures of every cell are kept in `results/`. Only the cells drawn in
the figures are downloaded.

To compute everything again from the public data, delete `results/` and run the same command. Skeletons, meshes and
synapse positions are then downloaded for every cell, and the cells are measured in 8 processes, which takes about
an hour. If a download fails, the run stops with a message; the next run continues with the cells that are missing.

The measures of a single cell of the female brain, by its FlyWire root ID (v783):

```bash
python -m c18n cell 720575940599755718
```

## Coupling matrix of a cell

The coupling between every two nodes of the skeleton of a cell, C<sub>ij</sub> = R<sub>ij</sub> / √(R<sub>ii</sub> R<sub>jj</sub>)
from the transfer resistances R, in Python from the root of the repository:

```python
from c18n import model, skeletons
from c18n.measures import SKELETON

morphology, edges, root = skeletons.cell_skeleton("fafb", "783", 720575940599755718, SKELETON)
edge_g, gleak, _ = model.passive_properties(morphology, morphology[:, 2:5], edges, root)
coupling = model.coupling(edges, edge_g, gleak)
```

`morphology` has one row per skeleton node, as in an SWC file (node, kind, x, y, z, radius, parent; µm), and the
matrix one row and one column per node in the same order. For a cell of the male optic lobe, use `"maol", "1.1"`
and its body ID. The matrix is dense, so the skeletons of the largest cells are too large for it;
`model.simplify_morphology` reduces a skeleton to a given number of nodes first, as for the coupling maps of
Figure 1.

`model.transfer_resistances(edges, edge_g, gleak)` gives R itself (voltage at node i per unit of current injected
at node j). The skeleton nodes of the cell's synapses, and from them the synapses per node:

```python
import numpy as np

input_nodes, output_nodes = skeletons.synapse_nodes("fafb", "783", 720575940599755718, morphology[:, 2:5])
inputs_per_node = np.bincount(input_nodes, minlength=len(morphology))
```

## Code

| Module | Content |
|---|---|
| `c18n/model.py` | The passive cable model on a skeleton: membrane and axial conductances, voltage ratios across every edge, electrical compartments. |
| `c18n/skeletons.py` | The skeleton of a cell and the repair of its broken branches with the cell mesh; synapses assigned to skeleton nodes. |
| `c18n/meshes.py` | Reads cell meshes from the public segmentations. |
| `c18n/measures.py` | The electrical and anatomical measures of one cell, and the same under other assumptions (membrane resistance, synaptic load, neurite radius, frequency). |
| `c18n/samples.py` | The cells of the study, and their measures read from or added to `results/`. |
| `c18n/statistics.py` | The statistics of the paper. |
| `c18n/figures.py` | The figures. |
| `c18n/literature.py` | Published physiology used as labels (read from the literature, not computed). |
| `c18n/data.py` | The data files and public downloads. |

## Data

In `data/`:

- `fafb_783_neurons.csv.gz`: the neurons of FlyWire v783 as Codex lists them, with cell type, super class, side,
  synapse counts, cable length, surface area and volume.
- `maol_1.1_neurons.csv.gz`: the neurons of the male optic lobe v1.1, with cell type and synapse counts.
- `type_names.csv`: the names of the FlyWire cell types in the male datasets, from the name mapping of Codex.
- `brain_mesh_v141.obj.gz`: the outline of the brain in Figure 1.

In `results/`: the measures of every cell of the study, one line per cell (JSON).

Downloaded when a cell is measured, from public storage and without an account: its skeleton, mesh and synapse
positions.

The data are those of the FlyWire connectome (Zheng et al. 2018, doi:10.1016/j.cell.2018.06.019; Dorkenwald et al.
2024, doi:10.1038/s41586-024-07558-y; Schlegel et al. 2024, doi:10.1038/s41586-024-07686-5; Matsliah et al. 2024,
doi:10.1038/s41586-024-07981-1) and of the male optic lobe (Nern et al. 2025, doi:10.1038/s41586-025-08746-0).

## Reproducibility

A run from the files in `results/` gives the same statistics and figures on every run. When cells are measured
again, the multi-output share can differ in its last digits (below 10⁻¹²), because the Lanczos iteration behind it
starts from a random vector.

## License

Apache License 2.0 for the code (see `LICENSE`). The data keep the terms of their sources.
