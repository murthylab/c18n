"""Command line of the study.

python -m c18n                 # statistics, tables and figures of the paper, in output/
python -m c18n cell <root ID>  # the measures of one FAFB cell
"""

import csv
import json
import os
import sys

import numpy as np

from c18n import figures, samples, statistics
from c18n.data import FAFB_DATASET, ROOT, VERSIONS
from c18n.measures import measure_cell

OUTPUT = f"{ROOT}/output"
# The files of the figures, by the parts that figures.make_figures draws.
FIGURES = {
    "electrical": "figure1",
    "synapses": "figure2",
    "combined": "figure3_top",
    "intermingling": "figure3_bottom",
    "size": "figure4",
    "share": "figure5",
    "electrical_rest": "figureS1",
    "combined_rest": "figureS2",
    "intermingling_rest": "figureS3",
    "size_rest": "figureS4",
    "share_rest": "figureS5",
    "physiology": "figureS6",
}
# Longer arrays (values per skeleton node of the example cells) are left out of findings.json.
MAX_VALUES = 1000


def _plain(value):
    # A value of the findings as JSON takes it: tuple keys joined by "|", arrays as lists.
    if isinstance(value, dict):
        return {
            "|".join(map(str, k)) if isinstance(k, tuple) else str(k): _plain(v)
            for k, v in value.items()
        }
    if isinstance(value, np.ndarray):
        if value.size > MAX_VALUES:
            return f"{value.size} values, not written"
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_table(name, table):
    # A table of columns of equal length as CSV.
    with open(f"{OUTPUT}/{name}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(table)
        writer.writerows(
            zip(*(np.asarray(column).tolist() for column in table.values()))
        )


def run():
    os.makedirs(OUTPUT, exist_ok=True)
    print("Measures of the cells (computed where results/ does not have them) ...")
    context = samples.context()
    failed = [e for errors in context["errors"].values() for e in errors]
    if failed:
        sys.exit(
            f"{len(failed)} cells could not be measured, e.g. {failed[0]}. Run again to retry them."
        )
    print("Statistics ...")
    f = statistics.main_findings(context)
    p = statistics.further_findings(context, f)
    for name, table in context["tables"].items():
        _write_table(f"cells_{name}", table)
    types = {
        **context["types"],
        "controls": context["controls"],
        "giant": p["large"]["t"],
    }
    for name, table in types.items():
        # With the names of the types in the male datasets (Nern et al. 2025), "" where a type has none.
        names = samples.janelia_names(table["type"])
        janelia = [names[tp][0] for tp in table["type"]]
        _write_table(f"types_{name}", {**table, "janelia_names": janelia})
    with open(f"{OUTPUT}/findings.json", "w") as file:
        json.dump(_plain({"main": f, "further": p}), file, indent=1, ensure_ascii=False)
    print("Figures ...")
    for part, svg in figures.make_figures(context, f, p).items():
        with open(f"{OUTPUT}/{FIGURES[part]}.svg", "wb") as file:
            file.write(svg)
    print(f"Written to {OUTPUT}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["cell"] and len(sys.argv) == 3:
        result = measure_cell(int(sys.argv[2]), VERSIONS[FAFB_DATASET])
        print(json.dumps(result, indent=1))
    elif not sys.argv[1:]:
        run()
    else:
        sys.exit(__doc__)
