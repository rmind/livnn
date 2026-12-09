<p align="center"><a href="https://github.com/rmind/livnn"><img src="./docs/livnn-light.svg" width="100px" border="0" alt="LivNN" /></a></p>

![TESTS](https://github.com/rmind/livnn/actions/workflows/tests.yaml/badge.svg)

Upstream at: https://github.com/rmind/livnn

**livnn** is a tiny neural network (NN) framework and library. It is written
primarily for convolutional neural networks (CNNs), with object detection
and classification in mind. However, it may be used for other purposes as well.

Objectives:
- Very lightweight C library. Support for Python bindings (pylivnn).
- Clean code, textbook references for learning, extensive unit tests.
- Focus on performance: optimized both for CPUs and GPUs.

It is written in C23 and is distributed under the BSD license.

**Work in progress**:
- GPU support uses OpenCL; requires more testing and benchmarking.
- TODO: Add CUDA support.

## Features

Supports arbitrary computational graphs with aggregations, copy gates, etc.

Currently supported layers:
- Convolutional
- Linear (fully connected)
- Batch normalization
- Pooling (avg/max)
- Softmax

Also, includes support for:
- Commonly used loss functions (MSE, Softmax-CCE, Sigmoid-BCE)
- Main optimizers (SGD with Momentum, AdamW)
- Various image augmentation techniques

## Documentation

See the [documentation here](docs/README.md).

## Usage

Install:
```shell
uv add livnn
```

Invoke:
```python
from livnn.activation import Sigmoid
from livnn.layer import Linear, WeightInitID
from livnn.loss import BCELoss
from livnn.optim import SGD
from livnn.nn import NN, Graph
from livnn.dataset import Dataset, DatasetItem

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
    graph=Graph(in_l),
    # training:
    training=True,
    batch_size=1,
    epochs=10000,
    optimizer=SGD(learning_rate=0.1),
)
ds = Dataset((1, 1, 1, 2), 1)
ds.add(
    [
        DatasetItem(inp, [out]) for inp, out in (
        ([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0))
    ]
)
nn.train(ds)
```

## Library development

```shell
git submodule update --init --recursive  # ensure you have submodules
docker-compose run lib bash
$ make -j8 tests
```
For more details on development, see [here](src/README.md).
