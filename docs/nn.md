# Introduction

## Tensor

_Tensor_ is a multi-dimensional array.  Tensor abstracts the dimensions and
the volume passed to the layers, therefore tensors are used as an input and
output of the layers.  In LivNN, the tensor is currently restricted to
4-dimensional array that represents the following:
```
[B = batch_size, C = channels, H = height, W = width]
```
Channels and batch items are stacked up together.  Example use:

```python
from livnn.tensor import Tensor
t = Tensor.from_list([[[[1]]]])
```

For the full documentation, see the page on [tensor API](tensor.md).

## Layers

Neural networks consist of neurons that have learnable weights and biases.
Each neuron receives some input, performs some mathematical operation (e.g.
a matrix dot product) and typically follows it with a non-linearity.  The
primitive building blocks to construct a neural network are called _layers_.

The neural network is constructed from the main layers, such as linear or
convolutional layer, activation functions and the loss (cost) function.
The activation functions and loss functions are implemented and provided
as layers.

See the [layers page](layers.md) for a full list and description.

## Computational graph

A neural network can have an architecture with complex links between the
layers.  Therefore, it is defined as a _computational graph_.  The graph
must be a directed acyclic graph (DAG).  The feed-forward operation starts
from one input layer (although the network may have several inputs).  There
must be one total loss function (layer), although the network may have
several outputs serving as results.

Consider the following graph:

```mermaid
graph LR
  x@{ shape: text, label: "x" }
  A((* 2))
  B((* 3))
  C((+ 0.5))
  D((²))
  E((*))

  x --> A
  A --> B
  A --> C
  A --> D
  B --> E
  C --> E
  D --> E
```

It would be defined and represented as follows, using the `>>` operator
to specify an edge (link):
```python
from livnn.layer import Add, AggrMul, Mul, Pow

A = Mul(c=2, input=(1, 1, 1))  # input layer: (channels, height, width)
B = Mul(c=3)
C = Add(c=0.5)
D = Pow(c=2)
E = AggrMul()

A >> (B, C, D) >> E
```

The input layers (i.e. layers without any incoming links) must specify the
dimensions of a single input item using the `input` parameter, as a tuple of
`(channels, height, width)` (see [Tensor](#tensor)); together with the batch
size, they define the shape `[batch_size, channels, height, width]` of the
tensors the network accepts.  Other layers must not specify it: their input
dimensions are derived from the preceding layers.

Once links are defined, the layers must be wrapped using a `Graph` object,
specifying the main input layer as a parameter:

```python
from livnn.nn import NN, Graph

graph = Graph(A)
```

## Neural network

The `NN` class ties together the computational graph and,
optionally, the optimizer into a single object.  It can be used for inference
or training.  Creating an instance builds the underlying native network: it
computes and allocates the tensor volumes for every layer and, in training
mode, also allocates the backpropagation buffers and initializes the weights.
Training mode is enabled if `epochs` is greater than zero or an `optimizer`
is specified; otherwise, the network can only be used for inference
(feed-forward).

```python
NN(
    *,
    batch_size: int,
    graph: Graph,
    epochs: int = 0,
    optimizer: Optional[Optim] = None,
)
```
- `batch_size` – the mini-batch size used for a single feed-forward /
  training step.
- `graph` – a `Graph` wrapping the computational graph (see above),
  constructed from the input layer: `Graph(input_layer)`.
- `epochs` – the number of passes over the whole dataset that
  [`train`](#training-backpropagation) will perform; a non-zero value
  enables training mode (which then also requires an optimizer).
- `optimizer` – an `Optim` instance (e.g. `SGD` or `AdamW`); see the page
  on [optimizers](optim.md).  Required for training (specifying it enables
  training mode); omit it for inference.

### Inference (feed-forward)

Reusing the computational graph defined above (`A >> (B, C, D) >> E`), we
can wrap it into an `NN` and feed it a sample input tensor:

```python
from livnn.nn import NN, Graph
from livnn.tensor import Tensor

# Inference-only
nn = NN(
    batch_size=1,
    graph=Graph(A),
)

x = Tensor.from_list([[[[2]]]])

# Feed-forward, starting at the input layer `A`.
A.forward(x)

# Read back the output of any layer in the graph.
print(A.output.to_list(flatten=True))  # [2]
print(E.output.to_list(flatten=True))  # [60]
```

Alternatively, use `NN.run(tensor)` to feed a single input through the
network for inference.

## Datasets

A `Dataset` holds the training items (inputs and their targets) and groups
them into mini-batches for [training](#training-backpropagation).  See
[datasets.md](datasets.md) for the full `Dataset`/`DatasetItem` API
description.

### Example

```python
from livnn.dataset import Dataset, DatasetItem

CASES = (
    # Values; XOR result.
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
)

# One item per mini-batch; we use "width" to represent the 2 values, while
# the rest of the 4D shape is just 1s. One target value (the XOR result)
# per item.

ds = Dataset((1, 1, 1, 2), 1)
ds.add([DatasetItem(inp, [out]) for inp, out in CASES])

print(len(ds))  # 4
```

## Training (backpropagation)

`NN.train(dataset)` runs the full training loop:
- It passes over the whole dataset.
- Repeats for the specified number of iterations i.e. `epochs`.
- The data is split into mini-batches of `batch_size` items.

For each mini-batch, it:
- Feeds the mini-batch tensor forward through the computational graph.
- Computes the total loss (and the first upstream gradient, `∂L/∂O`),
  using the mini-batch's targets.
- Runs backpropagation from the total loss layer through the graph,
  computing the local gradients (`∂L/∂W`, `∂L/∂B`) for every layer.
- Updates every layer's weights using the optimizer (see
  [optimizers](optim.md)).

The shape of dataset items must match the batch size and shape parameters
passed to the `NN`.  The computational graph must contain a loss layer.

### Example

```python
from livnn.activation import Sigmoid
from livnn.dataset import Dataset, DatasetItem
from livnn.layer import Linear, WeightInitID
from livnn.loss import BCELoss
from livnn.nn import NN, Graph
from livnn.optim import SGD
from livnn.tensor import Tensor

CASES = (
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
)

#
# A small MLP: 2 inputs -> 3 hidden units -> 1 output, each followed
# by a sigmoid, with a binary cross-entropy loss at the end.
#

in_l = Linear(
    outputs=3,
    input=(1, 1, 2),  # (channels, height, width)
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
    batch_size=1,
    epochs=10000,
    optimizer=SGD(learning_rate=0.1),
    graph=Graph(in_l),
)

ds = Dataset((1, 1, 1, 2), 1)
ds.add([DatasetItem(inp, [out]) for inp, out in CASES])
nn.train(ds)

# Evaluate the trained network.
for inp, out in CASES:
    nn.run(Tensor.from_list([[[inp]]]))
    prediction = loss_l.output.to_list(flatten=True)[0]
    print(f"{inp} -> {prediction} (expected {out})")
```
