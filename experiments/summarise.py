from collections import Counter, defaultdict
from itertools import product
from statistics import median

from common import CELLS, QUERIES, cell_counts, compare_cell, paper_table, read_csv, write_csv
from convverify import kernels
from convverify.encoding import PADDINGS

ANGLE_READINGS = {
    "0 degrees is the centre column": {},
    "0 and 90 degrees swapped": {"motion0": "motion90", "motion90": "motion0"},
    "45 and 135 degrees swapped": {"motion45": "motion135", "motion135": "motion45"},
    "both swapped": {"motion0": "motion90", "motion90": "motion0", "motion45": "motion135", "motion135": "motion45"},
}


def counts(cells, key, prefix):
    c = cells.get(key, Counter())
    return {f"{prefix}_safe": c["SAFE"], f"{prefix}_unsafe": c["UNSAFE"], f"{prefix}_timeout": c["TIMEOUT"]}


def paper_counts(paper, key):
    return dict(zip(("paper_verified", "paper_unsafe", "paper_timeout"), paper[key]))


def table1():
    paper = paper_table("mnist_fc")
    mine = cell_counts(read_csv(QUERIES / "table1_my_verifier_reflect.csv"))
    venus = cell_counts(read_csv(QUERIES / "table1_venus.csv"))
    rows = []
    for key in sorted(paper, key=lambda k: (kernels.FAMILIES.index(k[0]), k[1], k[2])):
        rows.append({"kernel": key[0], "s": key[1], "zbar": key[2], **counts(mine, key, "my_verifier"),
                     **counts(venus, key, "venus"), **paper_counts(paper, key),
                     "equal_to_paper": compare_cell(mine[key], paper[key])[0]})
    write_csv(CELLS / "table1.csv", rows)


def table2():
    paper = paper_table("resnet18")
    runs = {m: cell_counts([r for path in sorted(QUERIES.glob(f"table2_{m}*.csv")) for r in read_csv(path)])
            for m in ("my_resnet18", "authors_resnet18")}
    rows = []
    for key in sorted(paper, key=lambda k: (kernels.FAMILIES.index(k[0]), k[1], k[2])):
        row = {"kernel": key[0], "s": key[1], "zbar": key[2]}
        for model, cells in runs.items():
            row.update(counts(cells, key, model))
            row[f"{model}_complete"] = sum(cells[key].values()) == 50
            row[f"{model}_equal_to_paper"] = row[f"{model}_complete"] and compare_cell(cells[key], paper[key])[0]
        rows.append({**row, **paper_counts(paper, key)})
    write_csv(CELLS / "table2.csv", rows)


def table3():
    paper = {3: (0, 45, 0), 5: (0, 45, 0), 7: (0, 44, 1), 9: (0, 44, 1)}
    venus = defaultdict(Counter)
    for r in read_csv(QUERIES / "table3_pixel_box.csv"):
        venus[int(r["s"])][r["status"]] += 1
    distances = defaultdict(list)
    for r in read_csv(QUERIES / "pixel_box_realisability.csv"):
        distances[int(r["s"])].append(r)
    rows = []
    for s in (3, 5, 7, 9):
        rows.append({"s": s, "venus_safe": venus[s]["SAFE"], "venus_unsafe": venus[s]["UNSAFE"],
                     "venus_timeout": venus[s]["TIMEOUT"],
                     **dict(zip(("paper_verified", "paper_unsafe", "paper_timeout"), paper[s])),
                     "median_distance_convex_kernel": round(median(float(r["distance_convex"]) for r in distances[s]), 4),
                     "median_distance_any_kernel": round(median(float(r["distance_free"]) for r in distances[s]), 4)})
    write_csv(CELLS / "table3.csv", rows)


def setup_checks():
    paper = paper_table("mnist_fc")
    rows = []

    def add(check, variant, cells, columns, rename=None, sizes=kernels.SIZES):
        keys = [k for k in paper if k[0] in columns and k[1] in sizes]
        results = [compare_cell(cells[((rename or {}).get(k[0], k[0]), k[1], k[2])], paper[k]) for k in keys]
        rows.append({"check": check, "variant": variant, "cells": len(keys),
                     "equal_to_paper": sum(e for e, _ in results), "contradict_paper": sum(c for _, c in results)})

    for padding in PADDINGS:
        add("padding", padding, cell_counts(read_csv(QUERIES / f"table1_my_verifier_{padding}.csv")), kernels.FAMILIES)
    reflect = cell_counts(read_csv(QUERIES / "table1_my_verifier_reflect.csv"))
    motion = [f for f in kernels.FAMILIES if f.startswith("motion")]
    for reading, rename in ANGLE_READINGS.items():
        add("motion angle", reading, reflect, motion, rename)
    rule = cell_counts(read_csv(QUERIES / "table1_sharpen_rule.csv"))
    add("sharpen kernel", "the drawing, a diamond", reflect, ["sharpen"], sizes=(5, 7, 9))
    add("sharpen kernel", "the written rule", rule, ["sharpen"], {"sharpen": "sharpen_rule"}, (5, 7, 9))
    add("sharpen kernel", "the written rule with its stated count", rule, ["sharpen"],
        {"sharpen": "sharpen_rule_count"}, (5, 7, 9))
    write_csv(CELLS / "setup_checks.csv", rows)


def folding_ablation():
    groups = defaultdict(list)
    for r in read_csv(QUERIES / "folding_ablation.csv"):
        groups[(r["bounds"], int(r["s"]))].append(r)
    rows = [{"bounds": b, "s": s, "queries": len(g), "safe": sum(r["status"] == "SAFE" for r in g),
             "unsafe": sum(r["status"] == "UNSAFE" for r in g), "total_pieces": sum(int(r["pieces"]) for r in g),
             "closed_at_once": sum(r["closed_at_once"] == "True" for r in g),
             "median_first_layer_width": round(median(float(r["first_layer_width"]) for r in g), 6)}
            for (b, s), g in groups.items()]
    write_csv(CELLS / "folding_ablation.csv", rows)


def appendix_tables():
    # "" uses the CIFAR-10 test images, "_box_centre" the centres of the VNNLIB input boxes.
    for (table, benchmark, n), variant in product(((4, "oval21", 30), (5, "sri_resnet_a", 72)), ("", "_box_centre")):
        paths = [QUERIES / f"table{table}_{benchmark}{variant}.csv"]
        if not paths[0].exists():
            continue
        paper = paper_table(benchmark)
        cells = cell_counts([r for path in paths for r in read_csv(path)])
        rows = []
        for key in sorted(paper, key=lambda k: (kernels.FAMILIES.index(k[0]), k[1], k[2])):
            complete = sum(cells[key].values()) == n
            rows.append({"kernel": key[0], "s": key[1], "zbar": key[2], **counts(cells, key, "abcrown"),
                         "abcrown_error": cells[key]["ERROR"], "complete": complete, **paper_counts(paper, key),
                         "equal_to_paper": complete and compare_cell(cells[key], paper[key])[0]})
        write_csv(CELLS / f"table{table}{variant}.csv", rows)


def table3_cifar():
    path = QUERIES / "table3_pixel_box_cifar.csv"
    if not path.exists():
        return
    paper = {"oval21": {3: (0, 30, 0), 5: (0, 30, 0), 7: (0, 30, 0), 9: (0, 30, 0)},
             "sri_resnet_a": {3: (0, 71, 1), 5: (0, 72, 0), 7: (0, 71, 1), 9: (0, 72, 0)},
             "authors_resnet18": {s: (0, 50, 0) for s in (3, 5, 7, 9)},
             "my_resnet18": {s: (0, 50, 0) for s in (3, 5, 7, 9)}}
    cells = defaultdict(Counter)
    for r in read_csv(path):
        cells[(r["benchmark"], int(r["s"]))][r["status"]] += 1
    rows = [{"benchmark": b, "s": s, "abcrown_safe": cells[(b, s)]["SAFE"], "abcrown_unsafe": cells[(b, s)]["UNSAFE"],
             "abcrown_timeout": cells[(b, s)]["TIMEOUT"], "abcrown_error": cells[(b, s)]["ERROR"],
             **dict(zip(("paper_verified", "paper_unsafe", "paper_timeout"), paper[b][s]))}
            for b in paper for s in (3, 5, 7, 9)]
    write_csv(CELLS / "table3_cifar.csv", rows)


if __name__ == "__main__":
    for step in (table1, table2, table3, table3_cifar, appendix_tables, setup_checks, folding_ablation):
        step()
        print("done", step.__name__)
