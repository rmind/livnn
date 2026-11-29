from typing import Optional

from livnn.core import OptimizerID, OptimSpec


class Optim:
    spec: OptimSpec

    def __init__(self, *args, **kwargs):
        self.spec = OptimSpec(*args, **kwargs)
        self.args = args
        self.kwargs = kwargs

    def __str__(self):
        kvpairs = ",".join(f"{k}={v}" for k, v in self.kwargs.items())
        return f"{self.__class__.__name__}({kvpairs})"

    def __repr__(self):
        return str(self)

    def get_hyperparams(self):
        return self.kwargs


class SGD(Optim):
    """
    Stochastic gradient descent (SGD).
    """

    def __init__(
        self,
        learning_rate: float,
        l2_reg_strength: float = 0,
        momentum: Optional[float] = None,
    ):
        super().__init__(
            OptimizerID.SGD,
            learning_rate=learning_rate,
            l2_reg_strength=l2_reg_strength,
            sgd_momentum=momentum,
        )


class AdamW(Optim):
    """
    AdamW optimization algorithm.
    """

    def __init__(
        self,
        learning_rate: float,
        l2_reg_strength: float = 0,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-7,
        coupled: bool = True,
    ):
        super().__init__(
            OptimizerID.ADAMW,
            learning_rate=learning_rate,
            l2_reg_strength=l2_reg_strength,
            adamw_weight_decay=weight_decay,
            adamw_beta1=beta1,
            adamw_beta2=beta2,
            adamw_epsilon=epsilon,
            adamw_coupled=coupled,
        )
