#
# This file is in the public domain.
#

import pytest

from livnn.activation import Sigmoid
from livnn.core import LivnnInvalidValueError
from livnn.dataset import Dataset, DatasetItem
from livnn.layer import Add, AggrMul, Linear, Mul, Pow, WeightInitID
from livnn.loss import BCELoss
from livnn.nn import NN, Graph
from livnn.optim import SGD
from livnn.tensor import Tensor
from tests.conftest import approx


def test_nn_basic():
    """
    Basic linear forward and backprop.
    """

    # Define the layer and the neural network.
    l = Linear(
        outputs=4,
        input=(1, 2, 2),
        weight_init=WeightInitID.GLOROT_UNIFORM,
    )
    nn = NN(
        batch_size=1,
        # training
        training=True,
        optimizer=SGD(learning_rate=0.1),
        graph=Graph(l),
    )

    # Input and the loss gradient.
    inp = Tensor.from_list(
        [
            [
                [
                    [3, 2],
                    [0, 1],
                ],
            ],
        ]
    )
    loss_grad = Tensor.from_list(
        [
            [
                [
                    [-0.1, 0.2, 0.3, 0.4],
                ],
            ],
        ]
    )

    # Initialize the weights parameter.
    l.param(0).assign(
        [
            [0.11, 0.12, 0.13, 0.14],
            [0.31, 0.32, 0.33, 0.34],
            [0.01, 0.02, 0.03, 0.04],
            [1.01, 0.02, 0.03, 0.04],
        ],
    )
    # Initialize the bias parameter.
    l.param(1).assign(
        [
            [0, -1, 2, 0.5],
        ]
    )

    l.forward(inp)
    l.backprop(loss_grad)

    assert approx(l.output.to_list()) == approx(
        [
            [
                [
                    [0.709999],
                    [0.909999],
                    [2.109999],
                    [3.609999],
                ]
            ]
        ]
    )
    assert approx(l.grad.to_list()) == approx(
        [
            [
                [
                    [0.458000, 0.065999],
                    [0.074000, 0.082000],
                ]
            ]
        ]
    )
    assert approx(l.param(0).to_list()) == approx(
        [
            [
                [
                    [
                        0.109999,
                        0.119999,
                        0.129999,
                        0.140000,
                        0.310000,
                        0.319999,
                        0.330000,
                        0.340000,
                        0.009999,
                        0.019999,
                        0.029999,
                        0.039999,
                        1.009999,
                        0.019999,
                        0.029999,
                        0.039999,
                    ]
                ]
            ]
        ]
    )
    assert approx(l.param(1).to_list()) == approx(
        [
            [
                [
                    [0.0, -1.0, 2.0, 0.5],
                ]
            ]
        ]
    )


def test_nn_comp_graph():
    """
    Computational graph.
    """

    A = Mul(c=1, input=(1, 1, 1))
    B = Mul(c=3)
    C = Add(c=0.5)
    D = Pow(c=2)
    E = AggrMul()

    A >> (B, C, D) >> E

    nn = NN(
        graph=Graph(A),
        # training:
        training=True,
        batch_size=1,
        optimizer=SGD(learning_rate=0.1),
    )

    inp = Tensor.from_list([[[[2]]]])
    loss_grad = Tensor.from_list([[[[1]]]])

    A.forward(inp)
    E.backprop(loss_grad)

    assert A.output.to_list(flatten=True) == [2]
    assert A.grad.to_list(flatten=True) == [114]

    assert B.output.to_list(flatten=True) == [6]
    assert B.grad.to_list(flatten=True) == [30]

    assert C.output.to_list(flatten=True) == [2.5]
    assert C.grad.to_list(flatten=True) == [24]

    assert E.output.to_list(flatten=True) == [60]
    assert E.get_grad(B).to_list(flatten=True) == [10]
    assert E.get_grad(C).to_list(flatten=True) == [24]
    assert E.get_grad(D).to_list(flatten=True) == [15]


def test_nn_no_optimizer():
    """
    The optimizer is optional for inference, but required for training.
    """

    A = Mul(c=2, input=(1, 1, 1))
    nn = NN(batch_size=1, graph=Graph(A))
    nn.run(Tensor.from_list([[[[3]]]]))
    assert A.output.to_list(flatten=True) == [6]

    B = Mul(c=2, input=(1, 1, 1))
    with pytest.raises(LivnnInvalidValueError):
        NN(batch_size=1, graph=Graph(B), training=True)


def test_nn_xor():
    """
    Basic XOR training.
    """

    CASES = (
        # Values; XOR result.
        ([0, 0], 0),
        ([0, 1], 1),
        ([1, 0], 1),
        ([1, 1], 0),
    )

    in_l = Linear(
        outputs=3,
        input=(1, 1, 2),
        weight_init=WeightInitID.GLOROT_UNIFORM,
    )
    loss_l = BCELoss()
    (
        in_l
        >> Sigmoid()
        >> Linear(outputs=1, weight_init=WeightInitID.GLOROT_UNIFORM)
        >> Sigmoid()
        >> loss_l
    )

    nn = NN(
        graph=Graph(in_l),
        # training:
        training=True,
        batch_size=1,
        epochs=10000,
        optimizer=SGD(learning_rate=0.1),
    )

    ds = Dataset((1, 1, 1, 2), 1)
    ds.add([DatasetItem(inp, [out]) for inp, out in CASES])
    nn.train(ds)

    for inp, out in CASES:
        t = Tensor.from_list([[[inp]]])
        nn.run(t)
        result = loss_l.output.to_list(flatten=True)[0]

        if out:
            assert result > 0.99
        else:
            assert result < 0.01
