import gzip
import hashlib

from common import ROOT, download, read_csv

COMMIT = "ac970c9360423840f9f83a294cff55672fda454c"
URL = f"https://raw.githubusercontent.com/VNN-COMP/vnncomp2022_benchmarks/{COMMIT}/benchmarks"


def main():
    for row in read_csv(ROOT / "data" / "appendix_files.csv"):
        target = ROOT / "benchmarks" / row["benchmark"] / row["path"]
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == row["sha256"]:
            continue
        data = download(f"{URL}/{row['benchmark']}/{row['source']}")
        if row["source"].endswith(".gz"):
            data = gzip.decompress(data)
        assert hashlib.sha256(data).hexdigest() == row["sha256"], f"checksum mismatch for {row['path']}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print("fetched", row["benchmark"], row["path"])
    print("oval21 and sri_resnet_a are complete in", ROOT / "benchmarks")


if __name__ == "__main__":
    main()
