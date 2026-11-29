#
# This file is in the public domain.
#

from livnn.activation import Sigmoid
from livnn.layer import Add, AggrSum, Linear, Mul, Pow
from livnn.loss import BCELoss
from livnn.nn import Graph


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
