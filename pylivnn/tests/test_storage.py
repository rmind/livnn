#
# This file is in the public domain.
#

from tempfile import TemporaryDirectory

from livnn.layer import Linear, WeightInitID
from livnn.nn import NN, Graph
from livnn.optim import SGD
from livnn.tensor import Tensor
from tests.conftest import approx


def get_basic_nn():
    l = Linear(outputs=2, weight_init=WeightInitID.GLOROT_UNIFORM)
    nn = NN(
        width=1,
        height=1,
        channels=1,
        batch_size=1,
        training=True,
        epochs=1,
        optimizer=SGD(learning_rate=0.1),
        graph=Graph(l),
    )
    return nn, l


def test_nn_store():
    """
    Basic NN weights store/load.
    """

    nn0, l0 = get_basic_nn()
    l0.param(0).assign([[0.3, 0.7]])
    l0.param(1).assign([[0.6, 0.2]])

    nn1, l1 = get_basic_nn()
    with TemporaryDirectory() as temp_dir:
        nn0.save(f"{temp_dir}/test.w")
        nn1.load(f"{temp_dir}/test.w")

    assert l1.param(0).to_list(flatten=True) == approx([[0.3, 0.7]])
    assert l1.param(1).to_list(flatten=True) == approx([[0.6, 0.2]])
