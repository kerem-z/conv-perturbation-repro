import csv
import os
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from convverify import kernels

QUERIES = ROOT / "results" / "queries"
CELLS = ROOT / "results" / "cells"
WORK = ROOT / "work"


def download(url, tries=4):
    """The bytes at url. A failed download is tried again after 2, 4 and 8 seconds."""
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except OSError as error:
            if attempt == tries:
                raise
            print(f"download failed ({error}), trying again: {url}", file=sys.stderr)
            time.sleep(2 ** attempt)


def write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or list(rows[0])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_csv(path, row, columns):
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def paper_table(benchmark):
    return {(r["kernel"], int(r["s"]), float(r["strength"])): (int(r["verified"]), int(r["unsafe"]), int(r["timeout"]))
            for r in read_csv(ROOT / "data" / "paper_tables.csv") if r["benchmark"] == benchmark}


def cell_counts(rows, kernel_column="kernel"):
    cells = defaultdict(Counter)
    for r in rows:
        cells[(r[kernel_column], int(r["s"]), float(r["zbar"]))][r["status"]] += 1
    return cells


def compare_cell(counts, paper):
    v, u, t = paper
    equal = (counts["SAFE"], counts["UNSAFE"], counts["TIMEOUT"]) == (v, u, t)
    return equal, counts["UNSAFE"] > u + t or counts["SAFE"] > v + t


def progress(results, total, desc):
    try:
        from tqdm import tqdm
    except ImportError:
        return results
    return tqdm(results, total=total, desc=desc, unit="q", ncols=100, mininterval=0.3, file=sys.stdout)


def run_queries(pool, run, queries, desc):
    rows, counts = [], Counter()
    bar = progress(pool.imap(run, queries, chunksize=4), len(queries), desc)
    for row in bar:
        rows.append(row)
        counts[row["status"]] += 1
        if hasattr(bar, "set_postfix_str") and len(rows) % 25 == 0:
            bar.set_postfix_str(f"safe {counts['SAFE']}  unsafe {counts['UNSAFE']}  timeout {counts['TIMEOUT']}", refresh=False)
    if hasattr(bar, "set_postfix_str"):
        bar.set_postfix_str(f"safe {counts['SAFE']}  unsafe {counts['UNSAFE']}  timeout {counts['TIMEOUT']}")
        bar.close()
    return rows, counts


def grid(networks, images, families=kernels.FAMILIES, sizes=kernels.SIZES, strengths=kernels.STRENGTHS):
    return [(f, s, z, n, i) for f in families for s in sizes for z in strengths for n in networks for i in images]
