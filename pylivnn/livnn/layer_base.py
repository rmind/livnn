#
# Use is subject to license terms, as specified in the LICENSE file.
#

from collections.abc import Iterator
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from livnn.nn import NN
from livnn.core import LayerSpec
from livnn.tensor import Tensor

try:
    import pydot
except ImportError:
    pydot = None


LayerSpecList = list[LayerSpec]
LayerAdjacencyList = list[tuple[LayerSpec, LayerSpecList]]


class Layer:
    """
    Layer base class.

    It abstracts or handles:
        - Parameter capturing and passing.
        - Links between the layers.
        - Association with the NN object.
    """

    spec: LayerSpec
    label: str | None = None

    links: list["Layer"]
    origins: list["Layer"]

    _nn: Optional["NN"] = None

    def __init__(self, *args, **kwargs):
        self.spec = LayerSpec(*args, **kwargs)
        self.args = args
        self.kwargs = kwargs
        self.label = kwargs.get("label")
        self.links = []
        self.origins = []

    def __str__(self):
        kvpairs = ",".join(
            f"{k}={v}"
            for k, v in self.kwargs.items()
            if k not in ("label", "input", "activation", "operation", "loss")
            and v is not None
        )
        return f"{self.__class__.__name__}({kvpairs})"

    def __repr__(self):
        return str(self)

    def __rshift__(self, other):
        #
        # Right shift: use this operator to support graph definition,
        # i.e. to construct layer links.  Reminder of the semantics:
        #
        #   A >> B >> C
        #
        # Results in:
        #
        #   A.__rshift__(B)
        #   A.__rshift__(C)
        #
        others = other if isinstance(other, (list, tuple)) else (other,)
        for target in others:
            if not isinstance(target, Layer):
                raise TypeError(f"target {target!r} is not a layer")
            self.links.append(target)
            target.origins.append(self)
        return other

    def __rrshift__(self, other):
        #
        # Reflection of the right shift for "non-shiftable" objects.
        #
        # Reminder: lists, tuples, etc are not shiftable, therefore
        # [C] >> B invokes B.__rrshift__(C) instead.
        #
        for origin in other:
            origin >> self
        return self

    def set_assoc_nn(self, nn: "NN"):
        """
        Associate the neural network object (used internally).
        """
        self._nn = nn

    @property
    def nn(self) -> "NN":
        if not self._nn:
            raise RuntimeError("layer is not associated with a neural network")
        return self._nn

    @property
    def name(self) -> str:
        """
        Get a short and meaningful description of this layer as name.
        """
        if not self._nn:
            raise RuntimeError("layer is not associated with a neural network")
        return self._nn.get_layer_label(self)

    def get_hyperparams(self):
        """
        Get the hyper parameters set for this layer.
        """
        return self.kwargs

    def forward(self, inp: Tensor):
        """
        Feed-forward from this layer: pass the input tensor through the network.
        """
        return self.nn.forward(self, inp)

    def backprop(self, upstream_grad: Tensor):
        """
        Run the backpropagation, starting from this layer in the computational
        graph with the initial upstream gradient provided.
        """
        return self.nn.backprop(self, upstream_grad)

    @property
    def output(self) -> Tensor | None:
        """
        Tensor representing the output of this layer.
        """
        return self.nn.get_layer_output(self)

    def get_grad(self, edge_layer: "Layer") -> Tensor | None:
        """
        Tensor representing the gradient of a specified edge (branch).
        """
        return self.nn.get_layer_gradient(self, edge_layer)

    @property
    def grad(self) -> Tensor | None:
        """
        Tensor representing the gradient (with respect to input X),
        assuming there is only one edge (branch) to this layer.
        """
        return self.nn.get_layer_gradient(self)

    def param(self, index: int) -> Tensor | None:
        """
        Tensor representing the weights, bias or aux parameter.
        """
        return self.nn.get_layer_weights_param(self, index)

    def local_grad(self, index: int) -> Tensor | None:
        """
        Tensor representing the weights, bias or aux parameter gradient.
        """
        return self.nn.get_layer_local_grad(self, index)


class Graph:
    """
    Computational graph of the neural network layers.
    """

    def __init__(self, input_node: Layer):
        self.input = input_node
        self.label_node_map = {
            node.label: node for node in self._traverse(self.input)
        }

    @staticmethod
    def _traverse(input_node, origins: bool = False) -> Iterator:
        pending = [input_node]
        seen = set()
        while pending:
            node = pending.pop()
            if node not in seen:
                pending.extend(
                    reversed(tuple(node.origins if origins else node.links))
                )
                seen.add(node)
                yield node

    def get_layers(self) -> tuple[Layer]:
        """
        Get the list of layers.
        """
        return tuple(node for node in self._traverse(self.input))

    def get_inputs(self) -> tuple[Layer]:
        """
        Get the list of inputs i.e. nodes that have no origins (parents).
        """
        return tuple(
            node
            for node in self._traverse(self.input, origins=True)
            if not node.origins
        )

    def get_outputs(self) -> tuple[Layer]:
        """
        Get the list of outputs i.e. nodes that have no links (children).
        """
        return tuple(
            node for node in self._traverse(self.input) if not node.links
        )

    def get_adjacency_list(self) -> tuple[tuple[Layer, tuple[Layer]]]:
        """
        Get the adjacency lists, representing the DAG.
        """
        return tuple((node, node.links) for node in self._traverse(self.input))

    def get_edges(self) -> tuple[tuple[Layer, Layer]]:
        """
        Get the edges as (origin, target) pairs, grouped by the target
        and ordered by its origins i.e. the order of the layer inputs.

        Raises ValueError if an origin is not reachable from the input.
        """
        nodes = self.get_layers()
        edges = []
        for node in nodes:
            for origin in node.origins:
                if origin not in nodes:
                    raise ValueError(
                        f"layer {origin} is not reachable from the graph input"
                    )
            edges.extend((origin, node) for origin in node.origins)
        return tuple(edges)

    def set_assoc_nn(self, nn):
        """
        Associate the neural network object with the layers.
        """
        for node in self.get_layers():
            node.set_assoc_nn(nn)

    def get_dot_graph(self) -> str:
        """
        Get the graph in DOT language.
        """

        nodes = ""
        for parent in self._traverse(self.input):
            for child in parent.links or []:
                nodes += f'"{parent}" -> "{child}";\n'
        return f"digraph {{ rankdir=LR;\n{nodes}}}"

    def save_graph_svg(self, path: str):
        """
        Render the graph as an SVG image.
        """

        if pydot is None:
            raise Exception("pydot is not installed")
        dot_code = self.get_dot_graph()
        graph, *_ = pydot.graph_from_dot_data(dot_code)
        graph.write_svg(path)
