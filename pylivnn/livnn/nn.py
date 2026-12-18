#
# Use is subject to license terms, as specified in the LICENSE file.
#

from pathlib import Path
from typing import Optional

from livnn.core import NN as C_NN
from livnn.core import NNSpec
from livnn.dataset import Dataset
from livnn.layer_base import Graph, Layer
from livnn.optim import Optim
from livnn.tensor import Tensor


class NN:
    """
    A neural network instance.
    """

    nn: C_NN
    spec: NNSpec
    graph: Graph

    def __init__(
        self,
        *,
        batch_size: int,
        graph: Graph,
        epochs: int = 0,
        optimizer: Optional[Optim] = None,
    ):
        if not isinstance(graph, Graph):
            raise TypeError(
                f"parameter `graph' must be of type {Graph.__qualname__}"
            )
        if optimizer is not None and not isinstance(optimizer, Optim):
            raise TypeError(
                f"parameter `optimizer' must be of type {Optim.__qualname__}"
            )

        #
        # Get the layer spec objects and set the ID (index).
        #
        layers = tuple(layer.spec for layer in graph.get_layers())
        for i, layer_spec in enumerate(layers):
            layer_spec.set_index(i)

        #
        # Convert references to indexes in the layers list, one entry
        # per edge (the order of the edges determines the order of the
        # layer inputs, e.g. for the concatenation).  Format:
        #
        #   (
        #       (origin_0, (target_0, -1)),
        #       ...
        #   )
        #
        # Note: each targets list must be appended with -1 which serves
        # as a terminator of the array.
        #
        node_idx_map = {layer: i for i, layer in enumerate(graph.get_layers())}
        links = tuple(
            (node_idx_map[origin], (node_idx_map[target], -1))
            for origin, target in graph.get_edges()
        )

        self.spec = NNSpec(
            batch_size=batch_size,
            epochs=epochs,
            optimizer=optimizer.spec if optimizer else None,
            layers=layers,
            links=links,
        )
        self.graph = graph

        #
        # Finally, create the NN instance and associate the layers with it.
        #
        self.nn = C_NN(self.spec)
        self.graph.set_assoc_nn(self)

        #
        # Initialize: verifies the computational network, computes and
        # allocates the volumes, initializes the weights, etc.
        #
        # Training mode is implied by the epochs or the optimizer.
        #
        training = epochs > 0 or optimizer is not None
        self.nn.init(training=training)

    def _path_to_cstr(self, path, check_exists: bool = False):
        path = Path(path)
        if check_exists and not path.exists():
            raise FileNotFoundError(f"file {path} does not exist")
        return str(path)

    def forward(self, layer: Layer, input: Tensor):
        """
        Feed-forward from the given layer, passing the input tensor
        through the network.
        """
        return self.nn.forward(layer.spec, input)

    def backprop(self, layer: Layer, initial_gradient: Tensor):
        """
        Run the backpropagation, starting from the given layer in the
        computational graph with the initial upstream gradient provided.
        """
        return self.nn.backprop(layer.spec, initial_gradient)

    def get_layer_label(self, layer: Layer) -> str:
        """
        Label describing the given layer.
        """
        return self.nn.get_layer_label(layer.spec)

    def get_layer_output(self, layer: Layer) -> Tensor | None:
        """
        Tensor representing the output of the given layer.
        """
        return self.nn.get_layer_output(layer.spec, Tensor)

    def get_layer_gradient(
        self, layer: Layer, edge_layer: Optional[Layer] = None
    ) -> Tensor | None:
        """
        Tensor representing the gradient of the given layer with respect
        to its input X.
        """
        return self.nn.get_layer_gradient(
            layer.spec, Tensor, edge_layer.spec if edge_layer else None
        )

    def get_layer_weights_param(
        self, layer: Layer, param_id: int
    ) -> Tensor | None:
        """
        Tensor representing the weights, bias or aux parameter of the layer.
        """
        return self.nn.get_layer_weights_param(layer.spec, Tensor, param_id)

    def get_layer_local_grad(
        self, layer: Layer, param_id: int
    ) -> Tensor | None:
        """
        Tensor representing the weights, bias or aux parameter gradient.
        """
        return self.nn.get_layer_local_grad(layer.spec, Tensor, param_id)

    def load(self, path: str):
        self.nn.load(path)

    def save(self, path: str):
        self.nn.save(path)

    def run(self, input: Tensor):
        """
        Evaluate the input and get the prediction i.e. pass the tensor
        through the network and get the output.
        """
        return self.nn.run(input)

    def train(self, dataset: Dataset):
        """
        Train the neural network using the given dataset.
        """
        return self.nn.train(dataset)
