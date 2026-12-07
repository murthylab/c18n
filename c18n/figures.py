"""The figures of the paper (matplotlib, as SVG), from the measures of the cells and their statistics."""

import gzip
import io

import numpy as np

from c18n import model
from c18n.data import DATA
from c18n.measures import COMPARTMENT_THRESHOLD, MIXING_LEVEL, RM_FACTORS
from c18n.statistics import (
    COMPARTMENT_COLORS,
    EXAMPLE_CELLS,
    SEGREGATION,
    WIDE_FIELD_CELLS,
    _num,
    _um,
    cached_cell,
    example_cell,
    example_row,
)

# Colors (validated color-blind-safe set), each with one marker shape: orange circles for the local-processing
# side of the hypothesis (local label, non-uniform voltage, amacrine-like), blue squares for the pooling side
# (pooling label, uniform voltage, tangential), aqua triangles for ambiguous labels; violet and yellow for input
# and output synapses in the schematics; grays for everything else.
COLORS = {
    "local": "#eb6834",
    "pooling": "#2a78d6",
    "ambiguous": "#1baf7a",
    "input": "#6250d6",
    "output": "#eda100",
    "ink": "#0b0b0b",
    "secondary": "#52514e",
    "other": "#8a8a8a",
    "guide": "#777777",
    "neutral": "#f0efec",
}
FIGURE_WIDTH_IN = 7.2
# Resolution of the rasterized layers of the figures (the drawn cells; everything else is vector).
RASTER_DPI = 600
# Names as printed: database strings of the FlyWire annotation, and Janelia names with an "unclear" variant.
DISPLAY = {"LPT04_HST": "HST", "TmY9q__perp": "TmY9q⊥"}
# Example cells of the two other quadrants of Figure 3A: type, side (a giant type, from the table of the giant cells)
# or None (an optic lobe type: the measured cell with the median κ of its type), and the principal axes of the drawing.
QUADRANT_CELLS = (("H1", "right", (0, 1)), ("Dm15", None, (0, 1)))
SCALE_BAR_UM = 50
# The scale bar of the brain outlines of Figure 1A (µm).
BRAIN_BAR_UM = 100
# The enlarged view of Figures 1 and 2: the part of this example cell within a distance (µm, in space) of the
# injection site of Figure 1B, and the length of its scale bar (µm).
INSET_CELL = "CT1"
INSET_UM = 10
INSET_BAR_UM = 5
# Outline of the brain for Figure 1A (FAFB space, nm).
BRAIN_MESH = f"{DATA}/brain_mesh_v141.obj.gz"


def _median_cell(context, tp):
    # The measured cell of an optic lobe type whose κ is the median of its type (the lower of the middle two).
    table = context["tables"]["right"]
    rows = np.flatnonzero(table["type"] == tp)
    rows = rows[np.argsort(table["comp"][rows], kind="stable")]
    return int(table["rid"][rows[(len(rows) - 1) // 2]])


def _principal_view(cell, axes):
    """Skeleton nodes and input and output synapses of a cell (µm) on two principal axes of its skeleton nodes."""
    mean = cell["nodes"].mean(axis=0, dtype=float)
    _, vectors = np.linalg.eigh(np.cov((cell["nodes"] - mean).T))
    basis = vectors[:, ::-1][:, list(axes)]
    view = {key: (cell[key] - mean) @ basis for key in ("nodes", "inputs", "outputs")}
    # Each axis points to the side on which the skeleton reaches farther from its centre.
    sign = np.where(-view["nodes"].min(axis=0) > view["nodes"].max(axis=0), -1.0, 1.0)
    return {key: value * sign for key, value in view.items()}


def _example_model(cell):
    # The tree of an example cell reduced as in the Neuron Biophysics applet of Codex: edges, conductances and the soma.
    soma = model.injection_compartment(cell["morphology"])
    _, edges, _, owner, edge_g, gleak, _ = model.simplify_morphology(
        cell["morphology"],
        cell["edges"].tolist(),
        cell["root"],
        [soma],
        model.MAX_COMPARTMENTS,
    )
    return edges, edge_g, gleak, int(owner[soma])


def _example_coupling(cell):
    """The coupling map of the Neuron Biophysics applet of Codex for a cell: area-weighted mean coupling between parts of equal
    membrane area, ordered along the tree so that every branch is contiguous. Drawn, as in the applet, from the skeleton
    reduced to a few thousand nodes: the map of the whole skeleton would need its transfer resistance matrix.
    """
    edges, edge_g, gleak, soma = _example_model(cell)
    coupling = model.coupling(edges, edge_g, gleak)
    order, heads = model.tree_order(edges, gleak, soma)
    rows, columns, _ = model.map_parts(order, gleak, gleak, heads)
    return model.part_sums(model.part_sums(coupling, *rows).T, *columns).T


def _rc():
    c = COLORS
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "axes.linewidth": 0.6,
        "axes.edgecolor": c["secondary"],
        "axes.labelcolor": c["ink"],
        "axes.labelpad": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": c["secondary"],
        "ytick.color": c["secondary"],
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "legend.handletextpad": 0.0,
        "legend.borderaxespad": 0.1,
        "legend.borderpad": 0.1,
        "legend.labelspacing": 0.3,
        "lines.linewidth": 1.0,
        # Text stays text in the SVG.
        "svg.fonttype": "none",
        "svg.hashsalt": "c18n_paper",
    }


def _axes(fig, left, bottom, width, height, **kwargs):
    # Axes placed in inches from the lower left corner of the figure.
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **kwargs)


def _panel(fig, letter, left, top):
    # Panel letter at a position in inches from the lower left corner of the figure.
    w, h = fig.get_size_inches()
    fig.text(
        left / w,
        top / h,
        letter,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="top",
        color=COLORS["ink"],
    )


def _dots(ax, x, y, color, size=10, hollow=False, **kwargs):
    # Markers with a thin white ring, so overlapping points stay legible; hollow markers for a second kind.
    if hollow:
        kwargs.update(facecolors="white", edgecolors=color, linewidths=0.8)
    else:
        kwargs.setdefault("edgecolors", "white")
        kwargs.setdefault("linewidths", 0.3)
        kwargs["color"] = color
    return ax.scatter(x, y, s=size, **kwargs)


def _guide(ax, kind, value=0.0, **kwargs):
    # A reference line: "h" or "v" at a value, or "identity" over the current limits.
    style = dict(color=COLORS["guide"], lw=0.6, ls=(0, (4, 3)), zorder=1)
    style.update(kwargs)
    if kind == "h":
        ax.axhline(value, **style)
    elif kind == "v":
        ax.axvline(value, **style)
    else:
        ax.plot(ax.get_xlim(), ax.get_xlim(), **style)


def _shown(tp):
    return DISPLAY.get(tp, tp)


def _label(ax, text, xy, offset, ha="left", va="center"):
    # Direct label of a point, in text ink, with a hairline leader.
    c = COLORS
    ax.annotate(
        text,
        xy=xy,
        xytext=offset,
        textcoords="offset points",
        fontsize=6.5,
        color=c["secondary"],
        ha=ha,
        va=va,
        zorder=6,
        arrowprops=dict(
            arrowstyle="-", lw=0.4, color=c["guide"], shrinkA=0.5, shrinkB=2
        ),
    )


def _labels(ax, x, y, index, offsets):
    # Direct labels of the named types that are present: {type: (offset in points, alignment)}.
    for tp, (offset, ha) in offsets.items():
        if tp in index:
            _label(ax, _shown(tp), (x[index[tp]], y[index[tp]]), offset, ha=ha)


def _note(ax, text, x, y, ha="left", va="top"):
    ax.text(
        x,
        y,
        text.replace("-", "−"),
        transform=ax.transAxes,
        fontsize=7,
        color=COLORS["secondary"],
        ha=ha,
        va=va,
    )


def _plain_log(axis):
    from matplotlib.ticker import FuncFormatter

    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _size_curve(ax, l0_um, **kwargs):
    # The size rule comp = L / (L + L0) over the cable lengths of the figures (mm).
    curve = np.logspace(np.log10(0.2), np.log10(130), 200)
    ax.plot(curve, curve / (curve + l0_um / 1000), **kwargs)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 130)
    ax.set_ylim(0, 1)
    _plain_log(ax.xaxis)
    ax.set_xlabel("Cable length (mm)")
    ax.set_ylabel("Compartmentalization κ")


def _quadrant_views(context):
    # The example cells of the two other quadrants of Figure 3A, drawn as the two main example cells are.
    out = {}
    for tp, side, axes in QUADRANT_CELLS:
        cell = (
            example_cell(context, tp, side)
            if side
            else cached_cell(context, _median_cell(context, tp))
        )
        view = _principal_view(cell, axes)
        out[tp] = (cell, view, np.ptp(view["nodes"], axis=0) + 2 * _CELL_MARGIN_UM)
    return out


def _example_views(context):
    # The example cells with their drawing: (type, cell, view on two principal axes, extent with a margin in µm).
    out = []
    for tp, side, axes, _, _ in EXAMPLE_CELLS:
        cell = example_cell(context, tp, side)
        view = _principal_view(cell, axes)
        out.append(
            (tp, cell, view, np.ptp(view["nodes"], axis=0) + 2 * _CELL_MARGIN_UM)
        )
    return out


# Margin around a drawn cell (µm).
_CELL_MARGIN_UM = 3.0


def _cell_axes(fig, views, left, top, width, gap=0.15):
    """Axes for the example cells side by side at one scale, over a width in inches, hanging from top: the axes
    (with limits set, no frame) and the inches per µm."""
    scale = (width - gap * (len(views) - 1)) / sum(e[0] for _, _, _, e in views)
    axes, x = [], left
    for _, _, view, extent in views:
        w, h = extent * scale
        ax = _axes(fig, x, top - h, w, h)
        low = view["nodes"].min(axis=0) - _CELL_MARGIN_UM
        ax.set_xlim(low[0], low[0] + extent[0])
        ax.set_ylim(low[1], low[1] + extent[1])
        ax.axis("off")
        ax.set_rasterized(True)
        axes.append(ax)
        x += w + gap
    return axes, scale


def _figure_title(fig, x, y, text, sub=""):
    # A bold title and a gray line under it, centered at x (inches) above y.
    w, h = fig.get_size_inches()
    c = COLORS
    for dy, line, style in (
        (0.2 if sub else 0.06, text, {"fontsize": 8, "fontweight": "bold"}),
        (0.06, sub, {"fontsize": 7, "color": c["secondary"]}),
    ):
        if line:
            fig.text(x / w, (y + dy) / h, line, ha="center", va="bottom", **style)


def _scale_bar(ax, scale, x=0.1, y=0.1, length=SCALE_BAR_UM):
    # A scale bar of a length in µm in an axes measured in inches.
    c = COLORS
    bar = length * scale
    ax.plot([x, x + bar], [y, y], color=c["ink"], lw=1.0)
    ax.text(
        x + bar / 2,
        y + 0.04,
        f"{length} µm",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=c["secondary"],
    )


def _fig_xy(fig, ax, xy):
    # A point of an axes (data coordinates) in figure coordinates.
    return fig.transFigure.inverted().transform(ax.transData.transform(xy))


def _part_label(fig, ax, xy, text, offset=(0, -0.05), leader=False):
    """The name of a part of a drawn cell: text at an offset (inches) from a point of the axes. It is placed in
    figure coordinates, so that it stays text in the SVG while the cell is rasterized; with a hairline to the point
    if leader."""
    from matplotlib.lines import Line2D

    c = COLORS
    w, h = fig.get_size_inches()
    x, y = _fig_xy(fig, ax, xy)
    tx, ty = x + offset[0] / w, y + offset[1] / h
    if leader:
        fig.add_artist(Line2D([x, tx], [y, ty], lw=0.4, color=c["guide"]))
    fig.text(
        tx,
        ty,
        text,
        fontsize=6,
        color=c["secondary"],
        ha="center" if not offset[0] else "left" if offset[0] > 0 else "right",
        va="center" if not offset[1] else "bottom" if offset[1] > 0 else "top",
    )


def _cell_parts(fig, ax, tp, cell, view, left=False):
    # The parts of an example cell, named beside it (the terminals at the left where lines run below the cell).
    soma = view["nodes"][model.injection_compartment(cell["morphology"])]
    low = view["nodes"][:, 1].min()
    if tp == "HSE":
        _part_label(fig, ax, (np.median(view["inputs"][:, 0]), low), "dendrite")
        # Under the end of the axon, where most outputs lie (a few lie on the dendrite).
        ends = view["outputs"]
        ends = ends[ends[:, 0] > np.quantile(ends[:, 0], 0.25)]
        _part_label(
            fig, ax, (np.median(ends[:, 0]), np.quantile(ends[:, 1], 0.05)), "axon"
        )
        _part_label(fig, ax, soma, "cell body", (0.1, -0.12), leader=True)
    else:
        _part_label(
            fig,
            ax,
            (np.quantile(view["inputs"][:, 0], 0.12 if left else 0.5), low),
            "terminals",
            (-0.001 if left else 0, -0.05),
        )
        _part_label(fig, ax, soma, "cell body", (-0.2, 0.03))


def _inset_axes(
    fig, overview, cell, view, site, left, bottom, size, below=False, through=False
):
    """Axes that enlarge the surroundings of a site of a drawn cell (INSET_UM around it), with a frame and
    a scale bar, joined by two lines to a box that marks the place in the overview (to its right, or below it).
    Returns the axes and the skeleton edges with both ends within that distance of the site in space, or (through)
    everything that the box shows in the overview, at every depth.
    """
    from matplotlib.patches import ConnectionPatch, Rectangle

    c = COLORS
    radius, bar = INSET_UM, INSET_BAR_UM
    centre = view["nodes"][site]
    near = (
        (np.abs(view["nodes"] - centre) <= radius).all(axis=1)
        if through
        else np.linalg.norm(cell["nodes"] - cell["nodes"][site], axis=1) <= radius
    )
    edges = cell["edges"][near[cell["edges"]].all(axis=1)]
    ax = _axes(fig, left, bottom, size, size)
    ax.set_xlim(centre[0] - radius, centre[0] + radius)
    ax.set_ylim(centre[1] - radius, centre[1] + radius)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_color(c["secondary"])
    overview.add_patch(
        Rectangle(
            centre - radius,
            2 * radius,
            2 * radius,
            fill=False,
            edgecolor=c["ink"],
            linewidth=0.5,
            zorder=6,
        )
    )
    # From two corners of the box to the two nearest corners of the enlarged view.
    corners = (
        (((-1, -1), (0, 1)), ((1, -1), (1, 1)))
        if below
        else (((1, 1), (0, 1)), ((1, -1), (0, 0)))
    )
    for box_corner, inset_corner in corners:
        fig.add_artist(
            ConnectionPatch(
                xyA=centre + radius * np.asarray(box_corner),
                coordsA=overview.transData,
                xyB=inset_corner,
                coordsB=ax.transAxes,
                linewidth=0.4,
                color=c["guide"],
            )
        )
    x, y = centre - radius + 0.08 * 2 * radius
    ax.plot([x, x + bar], [y, y], color=c["ink"], lw=1.0, zorder=7)
    ax.text(
        x + bar / 2,
        y + 0.04 * 2 * radius,
        f"{bar} µm",
        ha="center",
        va="bottom",
        fontsize=6,
        color=c["secondary"],
        zorder=7,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
    )
    return ax, edges


def _scale_strip(fig, scale, left, bottom, length=SCALE_BAR_UM):
    # A scale bar of a length in µm at a place in inches, for cells drawn at scale inches per µm.
    width = length * scale + 0.3
    ax = _axes(fig, left, bottom, width, 0.3)
    _scale_bar(ax, scale, length=length)
    ax.set_xlim(0, width)
    ax.set_ylim(0, 0.3)
    ax.axis("off")


# The color ramp of the Neuron Biophysics applet of Codex (its coupling maps and arriving voltages), from 0 to 1.
RAMP = (
    "#424bb5",
    "#4294ff",
    "#19d5cd",
    "#4ef97d",
    "#acfb38",
    "#ecd13a",
    "#fd8d27",
    "#e14109",
    "#a11201",
)
# Neurites are drawn at their own thickness (twice the node radius), not thinner than this (points) and with
# radii capped (µm), so that fine branches stay visible and the cell body does not cover its surroundings.
_MIN_NEURITE_PT = 0.22
_MAX_RADIUS_UM = 3.0
# Width in inches of the two example cells side by side, in Figures 1 and 2.
_CELLS_WIDTH_IN = 6.9


def _ramp():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("c18n_codex", RAMP)


def _neurites(
    ax, points, cell, edges, scale, colors, order=None, floor=_MIN_NEURITE_PT
):
    """The skeleton edges of a cell as lines of the thickness of the neurite (the radius of the outer node of an
    edge; scale in inches per µm), with round ends. order: the edges in drawing order (last on top).
    """
    from matplotlib.collections import LineCollection

    edges = np.asarray(edges)
    radius = np.minimum(cell["morphology"][edges[:, 1], 5], _MAX_RADIUS_UM)
    widths = np.maximum(2 * radius * scale * 72, floor)
    colors = np.asarray(colors, dtype=object if isinstance(colors, str) else None)
    if order is not None:
        edges, widths = edges[order], widths[order]
        colors = colors if colors.ndim == 0 else colors[order]
    ax.add_collection(
        LineCollection(
            points[edges],
            colors=colors.tolist() if colors.ndim else str(colors),
            linewidths=widths,
            capstyle="round",
            joinstyle="round",
            rasterized=True,
        )
    )


def _figure_electrical(context, f, p, plt):
    """Figure 1: the two example cells in the brain, a current injection, their coupling maps and compartments."""
    from matplotlib.collections import PolyCollection

    c = COLORS
    ramp = _ramp()
    views = _example_views(context)
    level = COMPARTMENT_THRESHOLD
    cell_colors = {"HSE": c["pooling"], "CT1": c["local"]}

    # The brain outline of panel A (frontal view; µm, the y axis of the mesh points down).
    with gzip.open(BRAIN_MESH, "rt") as file:
        vertices = np.array(
            [line.split()[1:3] for line in file if line.startswith("v ")], dtype=float
        )
    triangles = vertices.reshape(-1, 3, 2) / 1000 * (1, -1)
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    brain_width = 3.42
    brain_scale = brain_width / (high[0] - low[0])
    brain_height = brain_scale * (high[1] - low[1])

    # Rows from the top (inches): A the brains, B the injection, C the coupling maps, D the compartments.
    scale = (_CELLS_WIDTH_IN - 0.15) / sum(e[0] for _, _, _, e in views)
    cells_height = max(e[1] for _, _, _, e in views) * scale
    map_size, inset_size, below = 2.05, 1.5, 0.6
    row = 0.5
    height = (
        0.45
        + brain_height
        + 0.3
        + 2 * (row + cells_height + below)
        + row
        + map_size
        + 0.5
    )
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, height))
    w_fig, h_fig = fig.get_size_inches()

    # A: each cell in the outline of the brain, seen from the front, in the color of its design.
    top = height - 0.45
    for i, (tp, cell, _, _) in enumerate(views):
        left = 0.12 + i * (brain_width + 0.12)
        _figure_title(fig, left + brain_width / 2, top - 0.05, tp)
        ax = _axes(fig, left, top - brain_height, brain_width, brain_height)
        ax.add_collection(
            PolyCollection(triangles, facecolors=c["neutral"], edgecolors="none")
        )
        _neurites(
            ax,
            cell["nodes"][:, :2] * (1, -1),
            cell,
            cell["edges"],
            brain_scale,
            cell_colors[tp],
            floor=0.16,
        )
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_rasterized(True)
    _scale_strip(fig, brain_scale, 0.12, top - brain_height - 0.22, BRAIN_BAR_UM)
    _panel(fig, "A", 0.1, height - 0.08)

    # B: a current injected at one input synapse; the voltage it reaches at every point, as a share of the voltage
    # at the injection site, in the colors of the applet. Strongly reached parts are drawn last.
    top = top - brain_height - 0.3 - row
    left = 0.15
    axes, scale = _cell_axes(fig, views, left, top, _CELLS_WIDTH_IN)
    inset_left = w_fig - inset_size - 0.12
    inset_bottom = top - cells_height - below + 0.08
    for ax, (tp, cell, view, _) in zip(axes, views):
        example = p["examples"][tp]
        values = example["arrived"][cell["edges"][:, 1]]
        order = np.argsort(values, kind="stable")
        _neurites(ax, view["nodes"], cell, cell["edges"], scale, ramp(values), order)
        box = ax.get_position()
        lit = example["lit"]
        _figure_title(
            fig,
            (
                (box.x0 + box.x1) / 2 * w_fig
                if tp != INSET_CELL
                else box.x0 * w_fig + 1.0
            ),
            top + 0.02,
            tp,
            f"{'100%' if lit > 0.995 else f'{lit:.1%}'} of the membrane above 1/e",
        )
        _cell_parts(fig, ax, tp, cell, view)
        site = view["nodes"][example["site"]]
        if tp == INSET_CELL:
            near, edges = _inset_axes(
                fig,
                ax,
                cell,
                view,
                example["site"],
                inset_left,
                inset_bottom,
                inset_size,
            )
            values = example["arrived"][edges[:, 1]]
            _neurites(
                near,
                view["nodes"],
                cell,
                edges,
                inset_size / (2 * INSET_UM),
                ramp(values),
                np.argsort(values, kind="stable"),
                floor=0.6,
            )
            ax = near
        # An arrow beside the injection site.
        ax.annotate(
            "",
            xy=site,
            xytext=(11, 11),
            textcoords="offset points",
            arrowprops=dict(
                arrowstyle="-|>", lw=0.9, color=c["ink"], shrinkA=0, shrinkB=2
            ),
            zorder=8,
        )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(cmap=ramp),
        cax=_axes(fig, left + 0.1, top - cells_height - below + 0.3, 1.5, 0.09),
        orientation="horizontal",
    )
    bar.set_ticks([0, level, 1], labels=["0", "1/e", "1"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.5, length=2)
    fig.text(
        (left + 1.72) / w_fig,
        (top - cells_height - below + 0.33) / h_fig,
        "Share of the voltage\nat the injection site",
        fontsize=7,
        ha="left",
        va="center",
        linespacing=1.15,
    )
    _scale_strip(fig, scale, left + 3.0, top - cells_height - below + 0.16)
    _panel(fig, "B", 0.1, top + 0.45)

    # C: the coupling maps of the two cells, in the same colors.
    top = top - cells_height - below - row
    x = (w_fig - 2 * map_size - 0.2 - 0.45) / 2
    first = x
    for tp, cell, _, _ in views:
        coupling = _example_coupling(cell)
        _figure_title(
            fig, x + map_size / 2, top, tp, f"κ = {p['examples'][tp]['comp']:.2f}"
        )
        ax = _axes(fig, x, top - map_size, map_size, map_size)
        image = ax.imshow(coupling, cmap=ramp, vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
        x += map_size + 0.2
    fig.text(
        (first + map_size + 0.1) / w_fig,
        (top - map_size - 0.08) / h_fig,
        "Parts of equal membrane area, from the cell body (top left) along the tree",
        ha="center",
        va="top",
        fontsize=7,
        color=c["secondary"],
    )
    bar = fig.colorbar(image, cax=_axes(fig, x - 0.08, top - map_size, 0.1, map_size))
    bar.set_label("Coupling", fontsize=7)
    bar.set_ticks([0, 0.5, 1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.5, length=2)
    _panel(fig, "C", 0.1, top + 0.45)

    # D: the electrical compartments of the two cells; colors tell neighboring compartments apart.
    top = top - map_size - 0.5 - row
    palette = np.asarray(COMPARTMENT_COLORS)
    axes, scale = _cell_axes(fig, views, left, top, _CELLS_WIDTH_IN)
    inset_bottom = top - cells_height - below + 0.08
    for ax, (tp, cell, view, _) in zip(axes, views):
        example = p["examples"][tp]
        _neurites(
            ax,
            view["nodes"],
            cell,
            cell["edges"],
            scale,
            palette[example["piece_color"][cell["edges"][:, 1]]],
        )
        box = ax.get_position()
        count = example["compartments"]
        _figure_title(
            fig,
            (
                (box.x0 + box.x1) / 2 * w_fig
                if tp != INSET_CELL
                else box.x0 * w_fig + 1.0
            ),
            top + 0.02,
            tp,
            f"{count:,} compartment{'' if count == 1 else 's'}",
        )
        if tp == INSET_CELL:
            near, edges = _inset_axes(
                fig,
                ax,
                cell,
                view,
                example["site"],
                inset_left,
                inset_bottom,
                inset_size,
                # All the compartments that the box holds, not only the one around the site.
                through=True,
            )
            _neurites(
                near,
                view["nodes"],
                cell,
                edges,
                inset_size / (2 * INSET_UM),
                palette[example["piece_color"][edges[:, 1]]],
                floor=0.6,
            )
    _scale_strip(fig, scale, left + 0.1, top - cells_height - below + 0.16)
    _panel(fig, "D", 0.1, top + 0.45)
    # Where the supplementary part (D) begins, in inches from the bottom.
    fig.c18n_split = top + 0.48
    return fig


def _figure_synapses(context, f, p, plt):
    """Figure 2: the synapses of the two example cells, and the loss from each input synapse to the outputs."""
    from matplotlib.colors import to_rgba

    c = COLORS
    seg = SEGREGATION
    views = _example_views(context)
    scale = (_CELLS_WIDTH_IN - 0.15) / sum(e[0] for _, _, _, e in views)
    cells_height = max(e[1] for _, _, _, e in views) * scale
    inset_size = 2.3
    height = 0.75 + cells_height + 0.35 + inset_size + 0.2
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, height))
    w_fig, h_fig = fig.get_size_inches()

    # A: the two cells at one scale with all their synapses, one polarized and one intermingled.
    left, top = 0.15, height - 0.75
    axes, scale = _cell_axes(fig, views, left, top, _CELLS_WIDTH_IN)
    for ax, (tp, cell, view, _), (_, _, _, arrangement, sub) in zip(
        axes, views, EXAMPLE_CELLS
    ):
        example = p["examples"][tp]
        _neurites(ax, view["nodes"], cell, cell["edges"], scale, c["other"])
        # All synapses, drawn in random order so that neither kind covers the other.
        points = np.concatenate([view["inputs"], view["outputs"]])
        colors = np.array(
            [to_rgba(c["input"])] * len(view["inputs"])
            + [to_rgba(c["output"])] * len(view["outputs"])
        )
        order = np.random.default_rng(0).permutation(len(points))
        ax.scatter(*points[order].T, s=0.55, c=colors[order], linewidths=0, zorder=2)
        box = ax.get_position()
        x = (box.x0 + box.x1) / 2 * w_fig if tp != INSET_CELL else box.x0 * w_fig + 1.0
        _figure_title(fig, x, top + 0.2, f"{tp}: {arrangement}", sub)
        fig.text(
            x / w_fig,
            (top + 0.13) / h_fig,
            f"segregation index {example[seg]:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
            color=c["secondary"],
        )
        _cell_parts(fig, ax, tp, cell, view, left=True)
        if tp == INSET_CELL:
            # The surroundings of the injection site of Figure 1B, enlarged: single synapses on the branches.
            site, radius = example["site"], INSET_UM
            near, edges = _inset_axes(
                fig, ax, cell, view, site, 2.2, 0.2, inset_size, below=True
            )
            _neurites(
                near,
                view["nodes"],
                cell,
                edges,
                inset_size / (2 * radius),
                c["other"],
                floor=0.6,
            )
            for key in ("inputs", "outputs"):
                close = (
                    np.linalg.norm(cell[key] - cell["nodes"][site], axis=1) <= radius
                )
                near.scatter(
                    *view[key][close].T,
                    s=9,
                    color=c[key[:-1]],
                    edgecolors="white",
                    linewidths=0.25,
                    zorder=2,
                    rasterized=True,
                )
    # Scale bar and color key under the first cell.
    _scale_strip(fig, scale, left + 0.05, 1.45)
    ax = _axes(fig, left, 0.75, 1.5, 0.55)
    for kind, name in (("input", "input synapses"), ("output", "output synapses")):
        ax.scatter([], [], s=18, color=c[kind], label=name)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, handletextpad=0.3)
    ax.axis("off")
    _panel(fig, "A", 0.1, height - 0.08)

    # B: the share of the voltage at each input synapse that is lost on the way to the output synapses.
    ax = _axes(fig, 5.05, 0.62, 1.95, 1.75)
    bins = np.linspace(0, 1, 41)
    for (tp, _, _, _), color in zip(views, (c["pooling"], c["local"])):
        example = p["examples"][tp]
        loss = example["input_loss"]
        ax.hist(
            loss,
            bins=bins,
            weights=np.full(len(loss), 1 / len(loss)),
            color=color,
            alpha=0.8,
            lw=0,
            label=f"{tp}, Λ = {example['io_loss']:.2f}",
        )
        ax.axvline(example["io_loss"], color=c["ink"], lw=0.9, ymax=0.97)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Voltage lost on the way to the outputs")
    ax.set_ylabel("Share of input synapses")
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 1.0), handletextpad=0.5)
    _panel(fig, "B", 4.62, 2.75)
    return fig


# Marker sizes (points squared) of the scatters: cell types, the groups that a panel compares, and
# the two example cells.
_TYPE_SIZE, _GROUP_SIZE, _EXAMPLE_SIZE = 10, 18, 34
# Cell types behind the groups of a panel: light gray dots.
_BACKGROUND = "#c4c3bf"


def _kappa_dots(ax, x, y, kappa, filled=None, size=_TYPE_SIZE, zorder=3):
    """Cell types colored by their compartmentalization on the ramp of Figure 1: filled with a thin white ring
    where filled is set (all, if not given), open elsewhere; the filled ones on top."""
    x, y, kappa = (np.asarray(v, dtype=float) for v in (x, y, kappa))
    filled = np.ones(len(x), dtype=bool) if filled is None else np.asarray(filled)
    colors = _ramp()(np.clip(kappa, 0, 1))
    ax.scatter(
        x[~filled],
        y[~filled],
        s=size,
        facecolors="white",
        edgecolors=colors[~filled],
        linewidths=0.8,
        zorder=zorder,
    )
    ax.scatter(
        x[filled],
        y[filled],
        s=size,
        c=colors[filled],
        edgecolors="white",
        linewidths=0.3,
        zorder=zorder + 0.1,
    )


def _color_bar(fig, left, bottom, height, ramp, label):
    # A slim vertical color scale from 0 to 1, placed in inches.
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    bar = fig.colorbar(
        ScalarMappable(Normalize(0, 1), ramp),
        cax=_axes(fig, left, bottom, 0.07, height),
    )
    bar.set_label(label, fontsize=7, labelpad=3)
    bar.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.5, length=2)


def _fill_handles(ax):
    # Legend entries of the filled and open markers of the cell types, in a neutral color.
    c = COLORS
    return [
        ax.scatter(
            [],
            [],
            s=_TYPE_SIZE,
            color=c["secondary"],
            edgecolors="white",
            linewidths=0.3,
            label=f"wide-field (≤ {WIDE_FIELD_CELLS} cells per optic lobe)",
        ),
        ax.scatter(
            [],
            [],
            s=_TYPE_SIZE,
            facecolors="white",
            edgecolors=c["secondary"],
            linewidths=0.8,
            label=f"more than {WIDE_FIELD_CELLS} cells per optic lobe",
        ),
    ]


def _example_mark(ax, tp, xy, color, offset, ha="left"):
    """One of the two example cells of Figures 1 and 2 (or its type) in a scatter: a larger marker with a dark ring,
    a circle for CT1 and a square for HSE, and its name in bold with a hairline."""
    from matplotlib import patheffects

    c = COLORS
    ax.scatter(
        [xy[0]],
        [xy[1]],
        s=_EXAMPLE_SIZE,
        marker="o" if tp == "CT1" else "s",
        color=[color],
        edgecolors=c["ink"],
        linewidths=0.9,
        zorder=7,
    )
    ax.annotate(
        tp,
        xy=xy,
        xytext=offset,
        textcoords="offset points",
        fontsize=7,
        fontweight="bold",
        color=c["ink"],
        ha=ha,
        va="center",
        zorder=8,
        # A white halo keeps the name legible over the points.
        path_effects=[patheffects.withStroke(linewidth=1.6, foreground="white")],
        arrowprops=dict(
            arrowstyle="-", lw=0.4, color=c["guide"], shrinkA=0.5, shrinkB=3.5
        ),
    )


# The mixing length at which the cell types whose mixing index does not reach its level within a millimeter are drawn.
_MIXING_SHOWN_UM = 1000
# The height of the row of the supplementary panel under the hypothesis.
_HYPOTHESIS_REST_IN = 3.2


def _figure_combined(context, f, p, plt):
    """Figure 3A and B: the hypothesis and the cell types on its plane; below them, Figure S2: the input-output loss
    against the compartmentalization of the cell types."""
    from matplotlib.patches import Rectangle

    c = COLORS
    t = context["types"]["right"]
    named = {tp: i for i, tp in enumerate(t["type"])}
    # The two main panels stand above the supplementary panel.
    up = _HYPOTHESIS_REST_IN
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 3.35 + up))

    # A: the hypothesis as a plane; only cells with both properties can process locally. Every quadrant has the same
    # layout: what the cell does, why, and a drawing of the example cell that belongs there.
    left, bottom, width, height = 0.8, up + 0.5, 3.0, 2.55
    ax = _axes(fig, left, bottom, width, height)
    for x, y in ((0, 0), (0, 0.5), (0.5, 0)):
        ax.add_patch(Rectangle((x, y), 0.5, 0.5, color=c["pooling"], alpha=0.14, lw=0))
    ax.add_patch(Rectangle((0.5, 0.5), 0.5, 0.5, color=c["local"], alpha=0.16, lw=0))
    views = {
        tp: (cell, view, extent) for tp, cell, view, extent in _example_views(context)
    }
    views.update(_quadrant_views(context))
    for x, y, text, sub, tp, color in (
        (0.25, 0.25, "Pooling", "one voltage, one output", "HSE", c["pooling"]),
        (0.25, 0.75, "Pooling", "isolated parts, one output", "H1", c["pooling"]),
        (0.75, 0.25, "Pooling", "many outputs, one voltage", "Dm15", c["pooling"]),
        (
            0.75,
            0.75,
            "Local processing",
            "isolated parts, many outputs",
            "CT1",
            c["local"],
        ),
    ):
        ax.text(
            x, y + 0.19, text, ha="center", va="center", fontsize=8, fontweight="bold"
        )
        ax.text(
            x,
            y + 0.125,
            sub,
            ha="center",
            va="center",
            fontsize=6.5,
            style="italic",
            color=c["secondary"],
        )
        if tp:
            # The cell at its own scale, in the lower part of its quadrant.
            cell, view, extent = views[tp]
            box_w, box_h = 1.25, 0.62
            scale = min(box_w / extent[0], box_h / extent[1])
            w, h = extent * scale
            cell_ax = _axes(
                fig,
                left + x * width - w / 2,
                bottom + (y - 0.25) * height + 0.1 + (box_h - h) / 2,
                w,
                h,
            )
            low = view["nodes"].min(axis=0) - _CELL_MARGIN_UM
            cell_ax.set_xlim(low[0], low[0] + extent[0])
            cell_ax.set_ylim(low[1], low[1] + extent[1])
            cell_ax.axis("off")
            cell_ax.set_rasterized(True)
            _neurites(
                cell_ax, view["nodes"], cell, cell["edges"], scale, color, floor=0.3
            )
            ax.text(
                x - 0.2,
                y + 0.04,
                tp,
                ha="left",
                va="center",
                fontsize=7,
                fontweight="bold",
                color=c["ink"],
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0.25, 0.75], ["polarized", "intermingled"])
    ax.set_yticks(
        [0.25, 0.75], ["compact", "compartmentalized"], rotation=90, va="center"
    )
    ax.tick_params(length=0)
    ax.set_xlabel("Synapse arrangement")
    ax.set_ylabel("Electrical structure")
    _panel(fig, "A", 0.1, up + 3.28)

    # B: the electrical measure against the anatomical one, on the plane of panel A: the mixing length runs from
    # long to short, as the synapse arrangement there runs from polarized to intermingled.
    large = p["large"]
    giants, amacrine = large["t"], large["amacrine"]
    ax = _axes(fig, 4.75, up + 0.5, 2.3, 2.05)
    shown = lambda um: np.clip(um, 1, _MIXING_SHOWN_UM)
    _dots(
        ax,
        shown(t["mixing_length_um"]),
        t["comp"],
        _BACKGROUND,
        _TYPE_SIZE - 2,
        zorder=1,
        label=f"optic lobe types ({len(t['type'])})",
    )
    for mask, color, marker, name in (
        (amacrine, c["local"], "o", f"amacrine-like giants ({large['n'][0]})"),
        (~amacrine, c["pooling"], "s", f"tangential giants ({large['n'][1]})"),
    ):
        _dots(
            ax,
            shown(giants["mixing_length_um"][mask]),
            giants["comp"][mask],
            color,
            _GROUP_SIZE,
            marker=marker,
            zorder=3,
            label=name,
        )
    index = {tp: i for i, tp in enumerate(giants["type"])}
    _labels(
        ax,
        shown(giants["mixing_length_um"]),
        giants["comp"],
        index,
        {
            "HSE": ((8, -10), "left"),
            "H1": ((8, 6), "left"),
            "CT1": ((-30, -16), "right"),
        },
    )
    _labels(
        ax,
        shown(t["mixing_length_um"]),
        t["comp"],
        named,
        {"Dm15": ((-16, 12), "right")},
    )
    ax.set_xscale("log")
    ax.set_xlim(_MIXING_SHOWN_UM * 1.3, 0.8)
    ax.set_ylim(0, 1)
    _plain_log(ax.xaxis)
    ax.set_xlabel("Mixing length (µm)")
    ax.set_ylabel("Compartmentalization κ")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), handletextpad=0.3)
    _panel(fig, "B", 4.1, up + 3.28)

    # Below: the input-output loss against comp, with the real synapses (colored by comp, as in every later figure) and
    # with the labels input and output shuffled.
    ax = _axes(fig, 0.8, 0.5, 2.2, 2.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _kappa_dots(ax, t["comp"], t["io_loss"], t["comp"], zorder=2)
    ax.scatter(
        t["comp"],
        t["io_loss_shuffled"],
        s=_TYPE_SIZE,
        marker="s",
        facecolors="none",
        edgecolors=c["secondary"],
        linewidths=0.5,
        zorder=3,
    )
    _guide(ax, "identity", zorder=4)
    ct1 = named["CT1"]
    _example_mark(
        ax,
        "CT1",
        (t["comp"][ct1], t["io_loss"][ct1]),
        _ramp()(t["comp"][ct1]),
        (6, -18),
        "center",
    )
    ax.set_xlabel("Compartmentalization κ")
    ax.set_ylabel("Input–output loss Λ")
    handles = [
        ax.scatter(
            [],
            [],
            s=_TYPE_SIZE,
            color=RAMP[-2],
            edgecolors="white",
            linewidths=0.3,
            label=f"real synapses, ρ = {f['comp_io_loss']['rho']:.2f}",
        ),
        ax.scatter(
            [],
            [],
            s=_TYPE_SIZE,
            marker="s",
            facecolors="none",
            edgecolors=c["secondary"],
            linewidths=0.5,
            label=f"labels shuffled, ρ = {f['comp_io_loss_shuffled']['rho']:.2f}",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        handletextpad=0.3,
    )
    return fig


def _figure_intermingling(context, f, p, plt):
    """Figure 3C and D and Figure S3: intermingling at two scales, the mixing length, and the excess loss."""
    from matplotlib.collections import LineCollection

    c = COLORS
    t = context["types"]["right"]
    seg = SEGREGATION
    named = {tp: i for i, tp in enumerate(t["type"])}
    wide = f["wide"]
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 5.6))

    # A: three toy arbors and their mixing index by scale.
    designs = {
        "intermingled": ("Intermingled", c["local"], "-", (5, 5), "left"),
        "layered": ("Layered", c["ambiguous"], (0, (5, 1.5)), (-4, 5), "right"),
        "polarized": ("Polarized", c["pooling"], (0, (1.5, 1.2)), (6, -13), "left"),
    }
    for row, (design, (name, color, dash, _, _)) in enumerate(designs.items()):
        toy = p["toys"][design]
        ax = _axes(fig, 0.25, 4.82 - row * 0.9, 1.55, 0.46)
        nodes = np.flatnonzero(toy["parent"] >= 0)
        ax.add_collection(
            LineCollection(
                [[toy["xy"][toy["parent"][n]], toy["xy"][n]] for n in nodes],
                colors=c["guide"],
                linewidths=0.5,
            )
        )
        # The cell body in the middle of the trunk, and one dot per synapse.
        ax.scatter(*toy["soma"], s=26, color=c["secondary"], zorder=5, linewidths=0)
        for key in ("inputs", "outputs"):
            ax.scatter(
                *toy["xy"][toy[key]].T,
                s=1.1,
                color=c[key[:-1]],
                linewidths=0,
                zorder=4,
            )
        ax.set_xlim(toy["xy"][:, 0].min() - 3, toy["xy"][:, 0].max() + 3)
        ax.set_ylim(toy["xy"][:, 1].min() - 2, toy["xy"][:, 1].max() + 2)
        ax.axis("off")
        ax.plot(
            [0.0, 0.09],
            [1.2, 1.2],
            transform=ax.transAxes,
            color=color,
            lw=1.8,
            ls=dash,
            clip_on=False,
        )
        ax.text(
            0.12,
            1.2,
            name,
            transform=ax.transAxes,
            fontsize=7,
            fontweight="bold",
            va="center",
        )
        ax.text(
            0.0,
            -0.12,
            f"segregation index {_num(toy['segregation'], '.2f')}\n"
            f"mixing length {_um(toy['mixing_length_um'])} µm",
            transform=ax.transAxes,
            fontsize=6.5,
            color=c["secondary"],
            va="top",
        )
    ax = _axes(fig, 2.45, 3.3, 1.5, 1.55)
    _guide(ax, "h", MIXING_LEVEL)
    for design, (name, color, dash, offset, ha) in designs.items():
        toy = p["toys"][design]
        ax.plot(p["toy_scales"], toy["curve"], color=color, lw=1.5, ls=dash)
        at = np.interp(
            toy["mixing_length_um"], p["toy_scales"], np.nan_to_num(toy["curve"])
        )
        ax.scatter(
            toy["mixing_length_um"],
            at,
            s=22,
            color=color,
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )
        ax.annotate(
            f"{_um(toy['mixing_length_um'])} µm",
            xy=(toy["mixing_length_um"], at),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.5,
            color=c["secondary"],
            ha=ha,
        )
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_ylim(0, 1.3)
    _plain_log(ax.xaxis)
    ax.set_xlabel("Path distance s (µm)")
    ax.set_ylabel("Mixing index")
    ax.text(
        1.15,
        MIXING_LEVEL - 0.03,
        f"{MIXING_LEVEL}",
        fontsize=6.5,
        color=c["secondary"],
        va="top",
    )
    _panel(fig, "C", 0.1, 5.53)

    # In (B) to (E) every type takes the color of its compartmentalization (the ramp of Figure 1); wide-field types
    # are filled, the others open. CT1, the example cell, is ringed in every panel.
    ramp, kappa, ct1 = _ramp(), t["comp"], named["CT1"]

    # B: mixing length against the segregation index.
    ax = _axes(fig, 4.7, 3.3, 1.9, 1.55)
    _kappa_dots(ax, t["mixing_length_um"], t[seg], kappa, wide)
    _labels(
        ax,
        t["mixing_length_um"],
        t[seg],
        named,
        {
            "Dm9": ((-4, 40), "center"),
            "LPi09": ((8, 36), "center"),
            "T4a": ((-16, 8), "right"),
            "Lawf2": ((-12, -2), "right"),
        },
    )
    _example_mark(
        ax,
        "CT1",
        (t["mixing_length_um"][ct1], t[seg][ct1]),
        ramp(kappa[ct1]),
        (2, 26),
        "center",
    )
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1300)
    ax.set_ylim(-0.04, 1.05)
    _plain_log(ax.xaxis)
    ax.set_xlabel("Mixing length (µm)")
    ax.set_ylabel("Segregation index")
    ax.legend(handles=_fill_handles(ax), loc="lower left", bbox_to_anchor=(-0.02, 1.0))
    _color_bar(fig, 6.7, 3.3, 1.55, ramp, "Compartmentalization κ")
    _panel(fig, "D", 4.15, 5.53)

    # C: mixing length against the relative minimum cut.
    ax = _axes(fig, 0.55, 0.45, 1.75, 1.75)
    _kappa_dots(ax, t["mixing_length_um"], t["mincut_rel"], kappa, wide)
    _example_mark(
        ax,
        "CT1",
        (t["mixing_length_um"][ct1], t["mincut_rel"][ct1]),
        ramp(kappa[ct1]),
        (34, 34),
    )
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1300)
    _plain_log(ax.xaxis)
    ax.set_xlabel("Mixing length (µm)")
    ax.set_ylabel("Relative min cut")
    _panel(fig, "E", 0.1, 2.4)

    # D: the mixing length in the left against the right optic lobe, for the types measured in both.
    ax = _axes(fig, 2.95, 0.45, 1.75, 1.75)
    left = context["types"]["left"]
    other = {tp: j for j, tp in enumerate(left["type"])}
    shared = np.array([i for i, tp in enumerate(t["type"]) if tp in other])
    x = t["mixing_length_um"][shared]
    y = left["mixing_length_um"][[other[tp] for tp in t["type"][shared]]]
    assert np.array_equal(x, p["mixing_pairs"][0][0])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 1300)
    ax.set_ylim(0.8, 1300)
    _guide(ax, "identity")
    _kappa_dots(ax, x, y, kappa[shared], wide[shared])
    at = int(np.flatnonzero(shared == ct1)[0])
    _example_mark(ax, "CT1", (x[at], y[at]), ramp(kappa[ct1]), (-14, 30), "center")
    _plain_log(ax.xaxis)
    _plain_log(ax.yaxis)
    ax.set_xlabel("Mixing length (µm), right optic lobe")
    ax.set_ylabel("Mixing length (µm), left optic lobe")
    _note(
        ax,
        f"ρ = {p['left_right']['mixing_length_um']:.2f}",
        0.96,
        0.05,
        ha="right",
        va="bottom",
    )
    _panel(fig, "F", 2.5, 2.4)

    # E: what the positions of real inputs and outputs add to the loss, against the segregation index.
    ax = _axes(fig, 5.4, 0.45, 1.6, 1.75)
    _guide(ax, "h")
    _kappa_dots(ax, t[seg], t["io_excess"], kappa, wide)
    _labels(
        ax,
        t[seg],
        t["io_excess"],
        named,
        {
            "Sm25": ((8, 2), "left"),
            "Sm33": ((8, -2), "left"),
            "Lawf1": ((-6, 9), "right"),
            "Lawf2": ((-2, -12), "right"),
        },
    )
    _example_mark(
        ax, "CT1", (t[seg][ct1], t["io_excess"][ct1]), ramp(kappa[ct1]), (22, 46)
    )
    ax.set_xlabel("Segregation index")
    ax.set_ylabel("Excess loss")
    r = p["excess"]
    _note(ax, f"ρ = {r['rho']:.2f}\ngiven size {r['partial']:.2f}", 0.2, 0.97)
    _panel(fig, "G", 4.9, 2.4)
    return fig


def _figure_size(context, f, p, plt):
    """Figure 4: the size rule, its replication, and comp against intermingling by sample and control."""
    c = COLORS
    t = context["types"]["right"]
    named = {tp: i for i, tp in enumerate(t["type"])}
    wide = f["wide"]
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 4.75))

    # A: comp against cable length, with the size rule at three membrane resistances.
    ax = _axes(fig, 0.5, 2.85, 3.6, 1.65)
    cable_mm = t["cable_um"] / 1000
    for l0, factor in zip(p["l0_rm"], (RM_FACTORS[0], 1, RM_FACTORS[1])):
        _size_curve(
            ax,
            l0,
            color=c["ink"] if factor == 1 else c["other"],
            lw=1.1 if factor == 1 else 0.8,
            zorder=4 if factor == 1 else 1,
        )
    # The color repeats the vertical axis, so that a type keeps its color in the other figures.
    _kappa_dots(ax, cable_mm, t["comp"], t["comp"], wide)
    for l0, text, at, offset, ha in (
        (p["l0_rm"][0], f"{RM_FACTORS[0]:g} × Rm", 1.3, (-5, 5), "right"),
        (p["l0_rm"][2], f"{RM_FACTORS[1]:g} × Rm", 12, (5, -8), "left"),
    ):
        ax.annotate(
            text,
            xy=(at, at / (at + l0 / 1000)),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.5,
            color=c["secondary"],
            ha=ha,
        )
    # The default curve, tied to its name by a hairline.
    _label(ax, "default Rm", (22, 22 / (22 + p["l0_rm"][1] / 1000)), (8, -13))
    _labels(
        ax,
        cable_mm,
        t["comp"],
        named,
        {
            "Dm13": ((12, -12), "left"),
            "Mi1": ((-30, 7), "right"),
            "T4a": ((24, -7), "left"),
        },
    )
    ct1 = named["CT1"]
    _example_mark(
        ax,
        "CT1",
        (cable_mm[ct1], t["comp"][ct1]),
        _ramp()(t["comp"][ct1]),
        (-2, -16),
        "center",
    )
    ax.legend(handles=_fill_handles(ax), loc="lower right", bbox_to_anchor=(1.0, 0.02))
    _panel(fig, "A", 0.1, 4.68)

    # B: the same types in the left optic lobe and in the male optic lobe.
    ax = _axes(fig, 5.2, 2.85, 1.65, 1.65)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _guide(ax, "identity")
    maol = context["maol"]
    shared = [i for i, tp in enumerate(t["type"]) if tp in maol]
    ax.scatter(
        t["comp"][shared],
        [maol[t["type"][i]][0] for i in shared],
        s=_TYPE_SIZE,
        marker="^",
        facecolors="none",
        edgecolors=c["other"],
        linewidths=0.5,
        zorder=2,
    )
    x, y = p["comp_left"]
    _kappa_dots(ax, x, y, x, size=_TYPE_SIZE - 2)
    ax.set_xlabel("κ, right optic lobe")
    ax.set_ylabel("κ, left or male optic lobe")
    handles = [
        ax.scatter(
            [],
            [],
            s=_TYPE_SIZE - 2,
            color=RAMP[-2],
            edgecolors="white",
            linewidths=0.3,
            label=f"left optic lobe, ρ = {p['left_right']['comp']:.2f}",
        ),
        ax.scatter(
            [],
            [],
            s=_TYPE_SIZE,
            marker="^",
            facecolors="none",
            edgecolors=c["other"],
            linewidths=0.5,
            label=f"male optic lobe, ρ = {f['maol_rho']:.2f}",
        ),
    ]
    ax.legend(handles=handles, loc="upper left", handletextpad=0.3)
    _panel(fig, "B", 4.6, 4.68)

    # C: comp against the two anatomical measures, by sample and control set.
    counts = {
        "right": f"Right optic lobe ({f['n_types']} types)",
        "left": f"Left optic lobe ({f['n_left_types']} types)",
        "brain": f"Whole brain ({f['brain_n']} cells)",
    }
    rows = (
        ("right", None, "no control"),
        ("right", "size", "given cable length and synapse count"),
        ("right", "cable", "given cable length"),
        ("right", "area", "given membrane area"),
        ("left", "size", "given cable length and synapse count"),
        ("brain", None, "no control"),
        ("brain", "size", "given cable length and synapse count"),
    )
    blocks = (
        (SEGREGATION, "segregation index", 2.75),
        ("mixing_length_um", "mixing length", 5.05),
    )
    for k, (measure, title, left_in) in enumerate(blocks):
        ax = _axes(fig, left_in, 0.45, 1.95, 1.8)
        _guide(ax, "v")
        y, previous = 0.0, None
        for sample, control, text in rows:
            if sample != previous:
                y -= 1.25 if previous else 0.0
                if k == 0:
                    ax.text(
                        -1.33,
                        y,
                        counts[sample],
                        transform=ax.get_yaxis_transform(),
                        fontsize=7,
                        color=c["ink"],
                        va="center",
                    )
                previous = sample
            y -= 1.0
            r = p["joint"][(sample, measure, control or "size")]
            key = "partial" if control else "rho"
            ax.plot(
                r[f"{key}_ci"], [y, y], color=c["ink"], lw=0.8, solid_capstyle="butt"
            )
            ax.scatter(
                r[key],
                y,
                s=16,
                facecolors=c["ink"] if control else "white",
                edgecolors=c["ink"],
                linewidths=0.8,
                zorder=3,
            )
            ax.text(
                0.93,
                y,
                _num(r[key], ".2f").replace("-", "−"),
                fontsize=6.5,
                color=c["secondary"],
                ha="right",
                va="center",
            )
            if k == 0:
                ax.text(
                    -0.04,
                    y,
                    text,
                    transform=ax.get_yaxis_transform(),
                    fontsize=7,
                    color=c["secondary"],
                    ha="right",
                    va="center",
                )
        ax.set_xlim(-0.8, 0.95)
        ax.set_ylim(y - 0.7, 0.7)
        ax.set_xticks([-0.5, 0, 0.5])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(f"ρ of κ with the {title}")
    _panel(fig, "C", 0.1, 2.45)
    return fig


def _figure_share(context, f, p, plt):
    """Figure 5: the giant cells against the size rule and neurite caliber, and their multi-output share."""
    c = COLORS
    right, brain = context["types"]["right"], context["tables"]["brain"]
    seg = SEGREGATION
    large = p["large"]
    t, amacrine = large["t"], large["amacrine"]
    index = {tp: i for i, tp in enumerate(t["type"])}
    groups = (
        (amacrine, c["local"], "o", f"amacrine-like ({large['n'][0]} types)"),
        (~amacrine, c["pooling"], "s", f"tangential ({large['n'][1]} types)"),
    )
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 7.3))

    # A: the giant cell types against the size rule and the optic lobe types.
    ax = _axes(fig, 0.55, 5.4, 2.45, 1.65)
    _size_curve(ax, f["l0"], color=c["ink"], lw=0.8, zorder=2)
    _dots(
        ax,
        right["cable_um"] / 1000,
        right["comp"],
        _BACKGROUND,
        _TYPE_SIZE - 2,
        zorder=1,
    )
    for mask, color, marker, name in groups:
        _dots(
            ax,
            t["cable_um"][mask] / 1000,
            t["comp"][mask],
            color,
            _GROUP_SIZE,
            marker=marker,
            zorder=3,
            label=name,
        )
    _labels(
        ax,
        t["cable_um"] / 1000,
        t["comp"],
        index,
        {
            "Am1": ((-16, -14), "right"),
            "VCH": ((10, -10), "left"),
            "H2": ((10, -6), "left"),
            "H1": ((-4, -22), "center"),
            "LPT04_HST": ((0, -16), "center"),
            "VS7": ((-7, -23), "center"),
        },
    )
    # The types of the two example cells, ringed in every panel.
    example = {"CT1": c["local"], "HSE": c["pooling"]}
    for tp, offset, ha in (("CT1", (-4, -15), "center"), ("HSE", (13, -4), "left")):
        at = (t["cable_um"][index[tp]] / 1000, t["comp"][index[tp]])
        _example_mark(ax, tp, at, example[tp], offset, ha)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, columnspacing=1.0)
    _panel(fig, "A", 0.1, 7.23)

    # B: the deviation from the size rule against neurite thickness.
    ax = _axes(fig, 4.4, 5.4, 2.45, 1.65)
    ax.axhspan(*p["ol_deviation_q"], color=c["neutral"], lw=0, zorder=0)
    _guide(ax, "h")
    for mask, color, marker, _ in groups:
        _dots(
            ax,
            t["diameter_um"][mask],
            t["deviation"][mask],
            color,
            _GROUP_SIZE,
            marker=marker,
            zorder=3,
        )
    _labels(
        ax,
        t["diameter_um"],
        t["deviation"],
        index,
        {
            "LPT04_HST": ((-14, 3), "right"),
            "H1": ((12, 6), "left"),
            "H2": ((-10, -9), "right"),
        },
    )
    # The two CH-cells lie side by side and share one label.
    dch = index["DCH"]
    _label(
        ax,
        "DCH, VCH",
        (t["diameter_um"][dch], t["deviation"][dch]),
        (-10, -14),
        "right",
    )
    for tp, offset, ha in (("CT1", (6, -13), "center"), ("HSE", (-13, 0), "right")):
        at = (t["diameter_um"][index[tp]], t["deviation"][index[tp]])
        _example_mark(ax, tp, at, example[tp], offset, ha)
    ax.set_xlim(0.4, 1.5)
    ax.set_ylim(-2.35, 0.85)
    ax.set_xlabel("Equivalent diameter (µm)")
    ax.set_ylabel("Deviation from the size rule (logit)")
    _note(ax, f"ρ = {large['diameter']['rho']:.2f}", 0.96, 0.97, ha="right")
    _panel(fig, "B", 3.85, 7.23)

    # C (a supplementary figure, below the cut): whole-brain sample: the share rises with comp and falls with the
    # segregation index.
    ax = _axes(fig, 0.55, 0.45, 2.2, 1.75)
    # Viridis: no orange and no pure blue, which stand for the two groups of giant cells in (A), (B) and (D).
    ramp = plt.cm.viridis
    order = np.argsort(brain[seg])
    ax.scatter(
        brain["comp"][order],
        brain["multi_output"][order],
        s=_TYPE_SIZE,
        c=brain[seg][order],
        cmap=ramp,
        vmin=0,
        vmax=1,
        edgecolors="white",
        linewidths=0.3,
    )
    _color_bar(fig, 2.85, 0.45, 1.75, ramp, "Segregation index")
    # The two example cells are in this sample.
    giant = context["tables"]["giant"]
    for (tp, side, *_), offset, ha in zip(
        EXAMPLE_CELLS, ((-10, 30), (-16, 4)), ("center", "right")
    ):
        rid = giant["rid"][example_row(context, tp, side)]
        i = int(np.flatnonzero(brain["rid"] == rid)[0])
        _example_mark(
            ax,
            tp,
            (brain["comp"][i], brain["multi_output"][i]),
            ramp(brain[seg][i]),
            offset,
            ha,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1)
    ax.set_xlabel("Compartmentalization κ")
    ax.set_ylabel("Multi-output share")
    _note(ax, f"{len(brain['comp'])} cells,\nwhole brain", 0.04, 0.97)
    _panel(fig, "C", 0.1, 2.4)

    # D (panel C of the main figure): the share of the giant cell types against comp, over the optic lobe types.
    ax = _axes(fig, 2.0, 2.95, 3.3, 1.7)
    _dots(
        ax,
        right["comp"],
        right["multi_output"],
        _BACKGROUND,
        _TYPE_SIZE - 2,
        zorder=1,
    )
    for mask, color, marker, _ in groups:
        _dots(
            ax,
            t["comp"][mask],
            t["multi_output"][mask],
            color,
            _GROUP_SIZE,
            marker=marker,
            zorder=3,
        )
    _labels(
        ax,
        t["comp"],
        t["multi_output"],
        index,
        {
            "DCH": ((12, 10), "left"),
            "VCH": ((10, -8), "left"),
            "H1": ((12, -5), "left"),
            "H2": ((-8, 12), "right"),
            "LPT04_HST": ((8, -9), "left"),
            "Li32": ((-12, 2), "right"),
        },
    )
    for tp, offset, ha in (("CT1", (-24, 12), "right"), ("HSE", (0, 13), "center")):
        at = (t["comp"][index[tp]], t["multi_output"][index[tp]])
        _example_mark(ax, tp, at, example[tp], offset, ha)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 1)
    ax.set_xlabel("Compartmentalization κ")
    ax.set_ylabel("Multi-output share")
    _panel(fig, "D", 1.45, 4.88)
    return fig


def _figure_physiology(context, f, p, plt):
    """Figure S6: the types with published physiology on the size rule, and how well each score separates them."""
    c = COLORS
    t = context["types"]["right"]
    named = {tp: i for i, tp in enumerate(t["type"])}
    physiology, units = p["physiology"], p["units"]
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 3.05))
    styles = {
        "local": (c["local"], "o"),
        "pooling": (c["pooling"], "s"),
        "ambiguous": (c["ambiguous"], "^"),
    }

    # A: optic lobe types, the units with voltage evidence (filled, named) and the types with calcium evidence.
    ax = _axes(fig, 0.5, 0.5, 4.0, 2.0)
    _size_curve(ax, f["l0"], color=c["ink"], lw=0.8, zorder=2)
    labeled = {tp for unit in units.values() for tp in unit[2]}
    rest = np.array([tp not in labeled for tp in t["type"]])
    _dots(
        ax,
        t["cable_um"][rest] / 1000,
        t["comp"][rest],
        _BACKGROUND,
        _TYPE_SIZE - 2,
        zorder=1,
    )
    for label, kind, members, _ in units.values():
        if kind == "voltage" and label != "ambiguous":
            continue
        color, marker = styles[label]
        i = [named[tp] for tp in members]
        _dots(
            ax,
            t["cable_um"][i] / 1000,
            t["comp"][i],
            color,
            _GROUP_SIZE,
            marker=marker,
            hollow=True,
            zorder=3,
        )
    offsets = {
        "LMa1": ((-12, 12), "right"),
        "Dm9": ((-16, 12), "right"),
        "Y3": ((12, -12), "left"),
        "LC14b": ((-24, 8), "right"),
        "Lawf2": ((-22, 4), "right"),
        "LC11": ((14, -2), "left"),
        "LPLC2": ((16, -10), "left"),
        "LC4": ((12, -12), "left"),
        "Tm1": ((15, -10), "left"),
        "T4": ((-22, 29), "center"),
        "T5": ((-18, 19), "center"),
    }
    for unit, non_uniform, _, values, _ in physiology["voltage_rows"]:
        color, marker = styles["local" if non_uniform else "pooling"]
        at = (values["cable_um"] / 1000, values["comp"])
        if unit == "CT1":
            # The example cell of Figures 1 and 2.
            _example_mark(ax, unit, at, color, (-12, -13), "center")
            continue
        _dots(ax, *at, color, _GROUP_SIZE + 4, marker=marker, zorder=4)
        offset, ha = offsets.get(unit, ((8, 8), "left"))
        _label(ax, unit, at, offset, ha=ha)
    _labels(
        ax,
        t["cable_um"] / 1000,
        t["comp"],
        named,
        {
            "Pm09": ((-8, 24), "center"),
            "TmY16": ((40, -14), "left"),
            "LPi11": ((40, -14), "left"),
            "Dm13": ((34, -8), "left"),
            "LPi09": ((-24, 14), "right"),
        },
    )
    handles = [
        ax.scatter(
            [], [], s=24, marker="o", color=c["local"], label="local, voltage studies"
        ),
        ax.scatter(
            [],
            [],
            s=24,
            marker="s",
            color=c["pooling"],
            label="pooling, voltage studies",
        ),
        ax.scatter(
            [],
            [],
            s=22,
            marker="o",
            facecolors="white",
            edgecolors=c["local"],
            linewidths=0.8,
            label="local, calcium",
        ),
        ax.scatter(
            [],
            [],
            s=22,
            marker="s",
            facecolors="white",
            edgecolors=c["pooling"],
            linewidths=0.8,
            label="pooling, calcium",
        ),
        ax.scatter(
            [],
            [],
            s=22,
            marker="^",
            facecolors="white",
            edgecolors=c["ambiguous"],
            linewidths=0.8,
            label="ambiguous",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    _panel(fig, "A", 0.1, 2.98)

    # B: how well each score separates the two groups, with bootstrap intervals.
    ax = _axes(fig, 5.75, 0.5, 1.3, 2.0)
    _guide(ax, "v", 0.5)
    scores = (
        ("comp", "Compartmentalization κ"),
        ("multi_output", "Multi-output share"),
        ("cable_um", "Cable length"),
        ("beyond", "κ beyond size"),
    )
    for k, (key, _) in enumerate(scores):
        for results, marker, dy, hollow in (
            (physiology["all"], "o", 0.16, False),
            (physiology["voltage"], "s", -0.16, True),
        ):
            if key in results:
                r = results[key]
                ax.plot(
                    r["ci"],
                    [-k + dy] * 2,
                    color=c["ink"],
                    lw=0.8,
                    solid_capstyle="butt",
                )
                _dots(
                    ax,
                    r["auc"],
                    -k + dy,
                    c["ink"],
                    _GROUP_SIZE,
                    marker=marker,
                    hollow=hollow,
                    zorder=3,
                )
    ax.set_yticks(range(0, -len(scores), -1), [name for _, name in scores])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.1, 1.03)
    ax.set_ylim(-len(scores) + 0.4, 0.6)
    ax.set_xticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("AUC")
    handles = [
        ax.scatter(
            [],
            [],
            s=17,
            marker="o",
            color=c["ink"],
            label=f"all units ({physiology['n'][0]} local, {physiology['n'][1]} pooling)",
        ),
        ax.scatter(
            [],
            [],
            s=17,
            marker="s",
            facecolors="white",
            edgecolors=c["ink"],
            linewidths=0.8,
            label=f"voltage studies ({physiology['voltage_n'][0]} local, {physiology['voltage_n'][1]} pooling)",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.03, 1.0))
    _panel(fig, "B", 4.62, 2.98)
    return fig


# Figures whose last panels are supplementary figures: the cut ("y", inches from the bottom: the part below; "x",
# inches from the left: the part to the right; None: set by the figure) and the new panel letters (None: no letter,
# for a part with one panel), and optionally the right edge of that part in inches.
FIGURE_SPLITS = {
    "electrical": ("y", None, {"D": None}),
    # The main parts of these two are stacked as one figure.
    "combined": ("y", _HYPOTHESIS_REST_IN, {}, 3.4),
    "intermingling": ("y", 2.45, {"E": "A", "F": "B", "G": "C"}),
    "size": ("y", 2.5, {"C": None}),
    "share": ("y", 2.45, {"D": "C", "C": None}, 3.6),
}


def make_figures(context, f, p):
    """The figures, and the supplementary parts of five of them, as SVG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    makers = {
        "electrical": _figure_electrical,
        "synapses": _figure_synapses,
        "combined": _figure_combined,
        "intermingling": _figure_intermingling,
        "size": _figure_size,
        "share": _figure_share,
        "physiology": _figure_physiology,
    }
    from matplotlib.transforms import Bbox

    def save(fig, box=None, letters=None):
        # The figure, or the part of it inside a box (inches), as a data URI. Axes and figure texts outside the
        # box are left out of the file; letters renames the panel letters inside it (None removes one), once.
        w, h = fig.get_size_inches()
        hidden = []
        if box is not None:
            inside = (
                lambda x, y: box.x0 <= x * w <= box.x1 and box.y0 <= y * h <= box.y1
            )
            for ax in fig.axes:
                position = ax.get_position()
                if not inside(
                    (position.x0 + position.x1) / 2, (position.y0 + position.y1) / 2
                ):
                    hidden.append(ax)
            for text in fig.texts:
                if not inside(*text.get_position()):
                    hidden.append(text)
                elif text.get_text() in (letters or {}) and text not in renamed:
                    text.set_text(letters[text.get_text()] or "")
                    renamed.append(text)
        for artist in hidden:
            artist.set_visible(False)
        buffer = io.BytesIO()
        fig.savefig(
            buffer,
            format="svg",
            dpi=RASTER_DPI,
            metadata={"Date": None},
            bbox_inches=box,
        )
        for artist in hidden:
            artist.set_visible(True)
        return buffer.getvalue()

    figures, renamed = {}, []
    with matplotlib.rc_context(_rc()):
        for name, make in makers.items():
            fig = make(context, f, p, plt)
            w, h = fig.get_size_inches()
            if name in FIGURE_SPLITS:
                axis, at, letters, *limit = FIGURE_SPLITS[name]
                at = fig.c18n_split if at is None else at
                # Main part: above a horizontal cut or left of a vertical one.
                main, rest = (
                    (
                        Bbox([[0, at], [w, h]]),
                        Bbox([[0, 0], [limit[0] if limit else w, at]]),
                    )
                    if axis == "y"
                    else (Bbox([[0, 0], [at, h]]), Bbox([[at, 0], [w, h]]))
                )
                figures[name] = save(fig, main, letters)
                figures[name + "_rest"] = save(fig, rest, letters)
            else:
                figures[name] = save(fig)
            plt.close(fig)
    return figures
