# Layers

This page lists and describes the currently available layers in the LivNN
framework.  Each section below provides the layer description, formula and
its Python API.  The documentation here also includes the activation functions
and loss functions, as they are implemented and provided as layers.

Notation in the formulas:
- `X` – input to a layer, `O` – output of a layer
- `W` – weights, `B` – bias
- `L` – the loss function, `T` – target / ground-truth label

## Weight initialization

Layers with learnable weights accept an optional `weight_init` parameter,
of type `WeightInitID`, which selects how the weights are initialized before
training.

- `WeightInitID.LECUN_NORMAL` – LeCun truncated-normal initialization;
  typically used with sigmoid or tanh activations.
- `WeightInitID.GLOROT_UNIFORM` – Glorot (Xavier) uniform initialization;
  typically used with linear or sigmoid-like activations.
- `WeightInitID.KAIMING_NORMAL` – Kaiming (He) normal initialization;
  typically used with ReLU and its variants.

## Input dimensions

Every layer accepts an optional `input` parameter: a `(channels, height,
width)` tuple with the dimensions of a single input item.  It must be
specified for the input layers (layers without incoming links) and only
for them; the input dimensions of the other layers are derived from the
preceding layers.

## General

### Convolutional
2D convolution operation.  Note: as with many frameworks, for efficiency,
the convolution operation is technically implemented as a mathematical
cross-correlation operation (sliding dot product).  Formula:
```math
O_{k,i,j} = \sum_{c=0}^{C-1} \sum_{m=0}^{K-1} \sum_{n=0}^{K-1}
    W_{k,c,m,n} \cdot X_{c,\; i \cdot s + m,\; j \cdot s + n} \;+\; B_k
```

Where $C$ is the number of input channels, $K$ is the kernel size, $s$ is
the stride and $k$ indexes the output filter (channel).

```python
Conv2D(kernel_size, filters, padding=0, stride=1, label=None, input=None, weight_init=None)
```
- `kernel_size` – size of the (square) convolution kernel.
- `filters` – number of output filters (output channels).
- `padding` – amount of zero-padding.
  - `Conv2D.PAD_HALFKSIZE` pads by `kernel_size // 2`.
- `stride` – step size of the sliding kernel.
- `label` – optional name for the layer.
- `weight_init` – weight initialization method.

### Linear (fully connected)
Linear (fully-connected) layer. It performs a linear transformation to the
input vector using the weights.  Formula:
```math
O = W X + B
```

```python
Linear(outputs, label=None, input=None, weight_init=None)
```
- `outputs` – number of output units.
- `label` – optional name for the layer.
- `weight_init` – weight initialization method.

### Batch normalization
Batch normalization: a technique to initially adjust the input values
such that they would have zero mean/unit variance and then learn whether
another distribution is better.  Formula:
```math
\mu = \frac{1}{N} \sum_{i=1}^{N} X_i, \qquad
\sigma^2 = \frac{1}{N} \sum_{i=1}^{N} (X_i - \mu)^2
```
```math
\hat{X} = \frac{X - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad
O = \gamma \hat{X} + \beta
```

Where $\mu$ and $\sigma^2$ are the mean and variance computed over the
mini-batch, $\epsilon$ is a small constant for numerical stability, and
$\gamma$ (scale) and $\beta$ (shift) are learnable parameters. $\gamma$
is initialized to 1 and $\beta$ to 0.

```python
BatchNorm(decay=None, epsilon=None, force_stats_calc=False, label=None, input=None)
```
- `decay` – decay rate for the running (exponential moving average) mean
  and variance; defaults to `0.1`.
- `epsilon` – $\epsilon$, the numerical-stability constant; defaults to `1e-5`.
- `force_stats_calc` – compute mini-batch statistics even when running in
  inference mode, instead of using the running mean/variance.
- `label` – optional name for the layer.

### Pooling (avg/max)
Pooling is a non-linear down-sampling operation.  Formula:
```math
O_{i,j} = \max_{(m,n) \,\in\, R_{i,j}} X_{m,n}
\qquad \text{(max pooling)}
```
```math
O_{i,j} = \frac{1}{|R_{i,j}|} \sum_{(m,n) \,\in\, R_{i,j}} X_{m,n}
\qquad \text{(average pooling)}
```

Where $R_{i,j}$ is the receptive field (pooling window) that maps to the
output position $(i,j)$.

```python
MaxPool(kernel_size, padding=0, stride=1, label=None, input=None)
AvgPool(kernel_size, padding=0, stride=1, label=None, input=None)
```
- `kernel_size` – size of the (square) pooling window.
- `padding` – amount of zero-padding applied to the input.
- `stride` – step size of the sliding window.
- `label` – optional name for the layer.

## Elementary operations

### Aggregation
Aggregation layers combine multiple incoming branches (a fan-in) into a
single output, by applying an element-wise operation across them.
```math
O = \sum_{i=1}^{N} X^{(i)} \qquad \text{(sum)}; \qquad
O = \prod_{i=1}^{N} X^{(i)} \qquad \text{(product)}
```

Where $N$ is the number of incoming branches and $X^{(i)}$ is the input
tensor from the $i$-th branch.

```python
AggrSum(label=None, input=None)
```
- `label` – optional name for the layer.

```python
AggrMul(label=None, input=None)
```
- `label` – optional name for the layer.

### Concatenation
Concatenation layer combines multiple incoming branches (a fan-in) by
stacking them along the channel dimension, in the order of the branches.
```math
O = \left[ X^{(1)}, X^{(2)}, \ldots, X^{(N)} \right], \qquad
C_O = \sum_{i=1}^{N} C^{(i)}
```

Where $N$ is the number of incoming branches, $X^{(i)}$ is the input
tensor from the $i$-th branch and $C^{(i)}$ is its number of channels.
The inputs may have a different number of channels, but their height
and width must be the same.  During backpropagation, each branch gets
its corresponding slice of the upstream gradient.

```python
Concat(label=None, input=None)
```
- `label` – optional name for the layer.

### Scalar
Scalar layers apply an element-wise operation between the input and a
fixed constant $c$.
```math
O = X + c \qquad \text{(add)}; \qquad
O = X \cdot c \qquad \text{(multiply)}; \qquad
O = X^{c} \qquad \text{(power)}
```

```python
Add(c, label=None, input=None)
```
- `c` – the constant added to the input.
- `label` – optional name for the layer.

```python
Mul(c, label=None, input=None)
```
- `c` – the constant the input is multiplied by.
- `label` – optional name for the layer.

```python
Pow(c, label=None, input=None)
```
- `c` – the exponent applied to the input.
- `label` – optional name for the layer.

## Activation functions

### Sigmoid
Sigmoid, the standard logistic function: transforms a continuous real
number into the range of (0, 1).  Formula:
```math
O = \sigma(X) = \frac{1}{1 + e^{-X}}
```

```python
Sigmoid(label=None, input=None)
```
- `label` – optional name for the layer.

### Tanh
Hyperbolic tangent function.  The output is between -1 and 1.  Formula:
```math
O = \tanh(X) = \frac{e^{X} - e^{-X}}{e^{X} + e^{-X}}
```

```python
Tanh(label=None, input=None)
```
- `label` – optional name for the layer.

### SiLU
Sigmoid-weighted linear unit (SiLU).  Formula:
```math
O = X \cdot \sigma(X) = \frac{X}{1 + e^{-X}}
```

```python
SiLU(label=None, input=None)
```
- `label` – optional name for the layer.

### ReLU
Rectified Linear Unit (ReLU): simply a threshold at zero.  Formula:
```math
O = \max(0, X)
```

```python
ReLU(label=None, input=None)
```
- `label` – optional name for the layer.

### Leaky-ReLU
Leaky ReLU: gives a small positive slope for negative inputs, instead
of cutting them off at zero.  Formula:
```math
O = \begin{cases} X & X > 0 \\ \alpha X & X \le 0 \end{cases}
\qquad (\alpha = 0.01)
```

```python
LeakyReLU(label=None, input=None)
```
- `label` – optional name for the layer.

### SELU
Scaled Exponential Linear Unit (SELU).  Formula:
```math
O = \lambda \begin{cases} X & X > 0 \\ \alpha (e^{X} - 1) & X \le 0 \end{cases}
\qquad (\alpha = 1.67326,\ \lambda = 1.05070)
```

```python
SELU(label=None, input=None)
```
- `label` – optional name for the layer.

## Loss functions

### Softmax CCE
Combined softmax and categorical cross-entropy (CCE) loss.  Formula:
```math
O_i = \frac{e^{X_i}}{\sum_j e^{X_j}}, \qquad
L = -\sum_i T_i \log(O_i)
```

```python
SoftmaxCCELoss(label=None, input=None)
```
- `label` – optional name for the layer.

### Sigmoid BCE
Combined sigmoid and binary cross-entropy (BCE) loss.  Formulas:
```math
O = \sigma(X) = \frac{1}{1 + e^{-X}}, \qquad
L = -\big(T \log(O) + (1 - T) \log(1 - O)\big)
```

```python
SigmoidBCELoss(label=None, input=None)
```
- `label` – optional name for the layer.

### Mean squared error
Mean squared error. Formula:
```math
L = \frac{1}{N} \sum_{i=1}^{N} (T_i - X_i)^2
```

```python
MSELoss(label=None, input=None)
```
- `label` – optional name for the layer.

### Binary cross entropy
Binary cross-entropy (BCE) loss (a standalone layer).  Formula:
```math
L = -\big(T \log(X) + (1 - T) \log(1 - X)\big)
```

```python
BCELoss(label=None, input=None)
```
- `label` – optional name for the layer.
