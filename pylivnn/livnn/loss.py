#
# Use is subject to license terms, as specified in the LICENSE file.
#

from typing import Optional

from livnn.core import LayerType, LossFuncID
from livnn.layer import Layer

#
# Loss pseudo-layers.
#


class SoftmaxCCELoss(Layer):
    """
    Combined softmax and categorical cross-entropy (CCE) loss.
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(LayerType.SOFTMAX_CCE_LOSS, label=label)


class SigmoidBCELoss(Layer):
    """
    Combined sigmoid and binary cross-entropy (BCE) loss.
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(LayerType.SIGMOID_BCE_LOSS, label=label)


class BCELoss(Layer):
    """
    Binary or Bernoulli cross-entropy loss.
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(
            LayerType.LOSS, loss=LossFuncID.BINARY_CROSS_ENTROPY, label=label
        )


class MSELoss(Layer):
    """
    Mean squared error (MSE).
    """

    def __init__(self, label: Optional[str] = None):
        super().__init__(
            LayerType.LOSS, loss=LossFuncID.MEAN_SQUARED_ERROR, label=label
        )
