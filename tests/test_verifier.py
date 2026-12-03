import random

import pytest

from convverify import networks, verifier
from experiments.common import QUERIES, read_csv

pytestmark = pytest.mark.skipif(not networks.MNIST_FC_DIR.exists(), reason="run experiments/fetch_mnist_fc.py")


def test_a_sample_of_table1_gives_the_recorded_results():
    rows = random.Random(0).sample(read_csv(QUERIES / "table1_my_verifier_reflect.csv"), 40)
    nets = {}
    for r in rows:
        net = nets.setdefault(r["network"], networks.mnist_fc_network(r["network"]))
        image, label = networks.mnist_fc_image(int(r["image"]))
        result = verifier.verify(net, image, label, r["kernel"], int(r["s"]), float(r["zbar"]))
        assert result.status == r["status"] and result.pieces == int(r["pieces"])


def test_every_bound_gives_the_same_verdict():
    net = networks.mnist_fc_network("mnist-net_256x4")
    image, label = networks.mnist_fc_image(3)
    verdicts = {verifier.verify(net, image, label, "box", 3, 1.0, bounds=b).status for b in verifier.BOUNDS}
    assert len(verdicts) == 1
