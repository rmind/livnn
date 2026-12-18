#
# Use is subject to license terms, as specified in the LICENSE file.
#

from typing import Optional

from livnn.core import LayerType, WeightInitID
from livnn.layer_base import Layer
from livnn.tensor_base import TensorDims

#
# AGGREGATIONS
#


class AggrSum(Layer):
    """
    Aggregation: sum the branches.
    """

    def __init__(
        self,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
    ):
        super().__init__(
            LayerType.AGGREGATION,
            operation="add",
            label=label,
            input=input,
        )


class AggrMul(Layer):
    """
    Aggregation: multiply the branches.
    """

    def __init__(
        self,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
    ):
        super().__init__(
            LayerType.AGGREGATION,
            operation="mul",
            label=label,
            input=input,
        )


#
# CONCATENATION
#


class Concat(Layer):
    """
    Concatenation: stack the branches along the channels.
    """

    def __init__(
        self,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
    ):
        super().__init__(
            LayerType.CONCAT,
            label=label,
            input=input,
        )


#
# SCALAR
#


class Add(Layer):
    """
    Scalar addition.
    """

    def __init__(
        self,
        c: float,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
    ):
        super().__init__(
            LayerType.SCALAR,
            operation="add",
            c=c,
            label=label,
            input=input,
        )


class Mul(Layer):
    """
    Scalar multiplication.
    """

    def __init__(
        self,
        c: float,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
    ):
        super().__init__(
            LayerType.SCALAR,
            operation="mul",
            c=c,
            label=label,
            input=input,
        )


class Pow(Layer):
    """
    Power function.
    """

    def __init__(
        self,
        c: float,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
    ):
        super().__init__(
            LayerType.SCALAR,
            operation="pow",
            c=c,
            label=label,
            input=input,
        )


#
# MAIN
#


class Conv2D(Layer):
    """
    Convolutional layer (2D).
    """

    PAD_HALFKSIZE = -2

    def __init__(
        self,
        kernel_size: int,
        filters: int,
        padding: int = 0,
        stride: int = 1,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
        weight_init: Optional[WeightInitID] = None,
    ):
        super().__init__(
            LayerType.CONV2D,
            kernel_size=kernel_size,
            filters=filters,
            padding=padding,
            stride=stride,
            label=label,
            input=input,
            weight_init=weight_init,
        )


class Linear(Layer):
    """
    Linear / fully-connected layer.
    """

    def __init__(
        self,
        outputs: int,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
        weight_init: Optional[WeightInitID] = None,
    ):
        super().__init__(
            LayerType.LINEAR,
            outputs=outputs,
            label=label,
            input=input,
            weight_init=weight_init,
        )


class BatchNorm(Layer):
    """
    Batch normalization.
    """

    def __init__(
        self,
        decay: Optional[float] = None,
        epsilon: Optional[float] = None,
        force_stats_calc: bool = False,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
        weight_init: Optional[WeightInitID] = None,
    ):
        super().__init__(
            LayerType.BATCH_NORM,
            decay=0 if decay is None else decay,
            epsilon=0 if epsilon is None else epsilon,
            force_stats_calc=force_stats_calc,
            label=label,
            input=input,
            weight_init=weight_init,
        )


class MaxPool(Layer):
    """
    Pooling layer that takes the maximum value.
    """

    def __init__(
        self,
        kernel_size: int,
        padding: int = 0,
        stride: int = 1,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
    ):
        super().__init__(
            LayerType.MAX_POOL,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            label=label,
            input=input,
        )


class AvgPool(Layer):
    """
    Pooling layer that takes the average value.
    """

    def __init__(
        self,
        kernel_size: int,
        padding: int = 0,
        stride: int = 1,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
    ):
        super().__init__(
            LayerType.AVG_POOL,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            label=label,
            input=input,
        )
