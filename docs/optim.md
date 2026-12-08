# Optimizers

A neural network is trained using an algorithm for stochastic optimization.
It is the logic that updates the weights during the backpropagation.
The optimizer is also the place where L2 regularization (sometimes referred
to as weight decay) is applied.  This page lists and describes the
currently available optimizers in the LivNN framework.

## Algorithms

Notation in the formulas below:
- `W` – the learnable parameters being updated
- `∂L/∂W` – local gradients (partial derivative w.r.t. `W`)
- `η` – the learning rate
- `λ` – L2 regularization strength / weight decay

### SGD

Stochastic gradient descent (SGD).  Formula:
```math
W \leftarrow W - \eta \cdot \frac{\partial L}{\partial W}
```

SGD with momentum; the velocity term $v$ is accumulated:
```math
v \leftarrow \mu v - \eta \cdot \frac{\partial L}{\partial W}, \qquad
W \leftarrow W + v
```

Where $\mu$ is the momentum coefficient.

```python
SGD(learning_rate, l2_reg_strength=0, momentum=None)
```
- `learning_rate` – the learning rate $\eta$; if `0`, it defaults to `0.01`.
- `l2_reg_strength` – L2 regularization strength $\lambda$
  ([see below](#l2-regularization)); `0` disables it.
- `momentum` – the momentum coefficient $\mu$; if `None` or `0`, plain SGD
  (without momentum) is used.

### AdamW

AdamW: ADAM (Adaptive Moment Estimation) with decoupled weight decay.
Formulas:
```math
m_t = \beta_1 m_{t-1} + (1 - \beta_1) \frac{\partial L}{\partial W}, \qquad
v_t = \beta_2 v_{t-1} + (1 - \beta_2) \left(\frac{\partial L}{\partial W}\right)^2
```
```math
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad
\hat{v}_t = \frac{v_t}{1 - \beta_2^t}
```
```math
W \leftarrow W - \eta \left( \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda W \right)
```

Where $\alpha$ is the step size, $\beta_1$ and $\beta_2$ are the exponential
decay rates of the moment estimates, $\epsilon$ is a small constant for
numerical stability, and $\lambda$ is the (decoupled) weight decay.

```python
AdamW(learning_rate, l2_reg_strength=0, weight_decay=0.01, beta1=0.9, beta2=0.999, epsilon=1e-7, coupled=True)
```
- `learning_rate` – the step size $\alpha$; if `0`, it defaults to `0.001`.
- `l2_reg_strength` – an additional L2 regularization strength $\lambda$
  ([see below](#l2-regularization)), applied via the gradient, independently
  of `weight_decay`.
- `weight_decay` – AdamW's own decoupled weight decay $\lambda$.
- `beta1` – the exponential decay rate $\beta_1$ for the first moment
  (mean) estimate.
- `beta2` – the exponential decay rate $\beta_2$ for the second moment
  (uncentered variance) estimate.
- `epsilon` – $\epsilon$, the numerical-stability constant.
- `coupled` – if `True` (the default; matches the common, e.g. PyTorch,
  behaviour), the weight decay term is scaled by the learning rate; if
  `False`, the decoupled decay from the original paper is applied as-is.

## L2 regularization

L2 regularization is applied by the optimizer by adding a penalty term to
the loss and, consequently, its gradient.  Formula:
```math
R(W) = \frac{1}{2} \sum W^2, \qquad L = L_{\text{loss}} + \lambda R(W)
```
```math
\frac{\partial L}{\partial W} \leftarrow \frac{\partial L}{\partial W} + \lambda W
```

The regularization is applied to the gradient before the optimizer's update
step. It is controlled by the `l2_reg_strength` constructor parameter, which
is supported by all optimizers.  Use zero to disable it.
