#
# This file is in the public domain.
#

from livnn.activation import Sigmoid
from livnn.layer import Add, AggrMul, AggrSum, Linear, Mul, Pow
from livnn.loss import BCELoss
from livnn.nn import NN, Graph
from livnn.optim import SGD


def test_basic_layers():
    layers = [
        Linear(outputs=3),
        Sigmoid(),
        Linear(outputs=1),
        BCELoss(),
    ]
    assert str(layers) == (
        "[Linear(outputs=3), Sigmoid(), Linear(outputs=1), BCELoss()]"
    )


def test_basic_comp_graph():
    """
    Test computation graph construction and correctness.

               ┌───► B ───┐
               │          │
      input ─► A ──► C ───┼─► E ─► output
               |          │
               └───► D ───┘
    """

    A = Mul(c=1, label="A")
    B = Mul(c=3, label="B")
    C = Add(c=0.5, label="C")
    D = Pow(c=2, label="D")
    E = AggrSum(label="E")

    # Computational graph
    A >> [B, C, D] >> E
    graph = Graph(A)

    assert str(graph.get_layers()) == (
        "(Mul(c=1), Mul(c=3), AggrSum(), Add(c=0.5), Pow(c=2))"
    )
    assert str(graph.get_inputs()) == "(Mul(c=1),)"
    assert str(graph.get_outputs()) == "(AggrSum(),)"
    assert str(graph.get_adjacency_list()) == (
        "((Mul(c=1), [Mul(c=3), Add(c=0.5), Pow(c=2)]), "
        "(Mul(c=3), [AggrSum()]), (AggrSum(), []), "
        "(Add(c=0.5), [AggrSum()]), (Pow(c=2), [AggrSum()]))"
    )


def test_layer_names():
    A = Mul(c=1, label="A")
    B = Mul(c=3, label="B")
    C = Add(c=0.5, label="C")
    D = Pow(c=2, label="D")
    E = AggrMul(label="E")

    A >> (B, C, D) >> E

    nn = NN(
        # input:
        width=1,
        height=1,
        channels=1,
        graph=Graph(A),
        # training:
        training=True,
        batch_size=1,
        epochs=1,
        optimizer=SGD(learning_rate=0.1),
    )
    names = tuple(layer.name for layer in (A, B, C, D, E))
    assert names == (
        "A/0/scalar:mul",
        "B/1/scalar:mul",
        "C/3/scalar:add",
        "D/4/scalar:pow",
        "E/2/aggregation:mul",
    )
