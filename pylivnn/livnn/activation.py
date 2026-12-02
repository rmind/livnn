#
# Use is subject to license terms, as specified in the LICENSE file.
#

from typing import Optional

from livnn.core import ActivationID, LayerType
from livnn.layer import Layer

#
# Activation pseudo-layers.
#


class Sigmoid(Layer):
    """
    Sigmoid, the standard logistic function: transforms a continuous real
    number into the range of (0, 1).
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(
            LayerType.ACTIVATION,
            activation=ActivationID.SIGMOID,
            label=label,
        )


class Tanh(Layer):
    """
    Hyperbolic tangent function.
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(
            LayerType.ACTIVATION,
            activation=ActivationID.TANH,
            label=label,
        )


class SiLU(Layer):
    """
    Sigmoid-weighted linear unit (SiLU).
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(
            LayerType.ACTIVATION,
            activation=ActivationID.SILU,
            label=label,
        )


class ReLU(Layer):
    """
    Rectified Linear Unit (ReLU): simply a threshold at zero.
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(
            LayerType.ACTIVATION,
            activation=ActivationID.RELU,
            label=label,
        )


class LeakyReLU(Layer):
    """
    Leaky ReLU: gives a small positive slope for negative inputs, instead
    of cutting them off at zero.
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(
            LayerType.ACTIVATION,
            activation=ActivationID.LEAKY_RELU,
            label=label,
        )


class SELU(Layer):
    """
    SELU: Scaled Exponential Linear Unit.
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(
            LayerType.ACTIVATION,
            activation=ActivationID.SELU,
            label=label,
        )
