import numpy as np

from common import QUERIES, write_csv
from table3_pixel_box import COUNTEREXAMPLES
from convverify.pixel_box import KERNEL_CLASSES, closest_kernel_distance


def main():
    rows = []
    for path in sorted(COUNTEREXAMPLES.glob("*.npz")):
        net, image, s = path.stem.rsplit("_", 2)
        data = np.load(path)
        row = {"network": net, "image": int(image), "s": int(s)}
        for kernel_class in KERNEL_CLASSES:
            row[f"distance_{kernel_class}"] = round(
                closest_kernel_distance(data["image"], data["x"].reshape(28, 28), int(s), kernel_class), 6)
        rows.append(row)
    write_csv(QUERIES / "pixel_box_realisability.csv", rows)
    print(f"{len(rows)} counterexamples checked")


if __name__ == "__main__":
    main()
