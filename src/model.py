"""Configurable multilayer perceptron for regression."""
from collections.abc import Sequence
import torch
import torch.nn as nn


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_layers: Sequence[int], output_dim: int,
                 activation: str = "tanh", weight_init: str = "xavier_uniform",
                 bias_init: float = 0.0, dtype: str = "float64") -> None:
        super().__init__()
        if input_dim <= 0 or output_dim <= 0 or not hidden_layers or any(x <= 0 for x in hidden_layers):
            raise ValueError("Network dimensions must be positive and hidden_layers cannot be empty")
        dtype_map = {"float32": torch.float32, "float64": torch.float64}
        if dtype not in dtype_map:
            raise ValueError("dtype must be 'float32' or 'float64'")
        self._torch_dtype = dtype_map[dtype]
        activations = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}
        if activation.lower() not in activations:
            raise ValueError("Unsupported activation")
        layers = []
        previous = input_dim
        for hidden in hidden_layers:
            layers.extend((nn.Linear(previous, hidden), activations[activation.lower()]()))
            previous = hidden
        layers.append(nn.Linear(previous, output_dim))  # linear output
        self.net = nn.Sequential(*layers)
        self._init_weights(weight_init, bias_init)
        self.to(dtype=self._torch_dtype)

    def _init_weights(self, weight_init: str, bias_init: float) -> None:
        initializers = {"xavier_uniform": nn.init.xavier_uniform_, "xavier_normal": nn.init.xavier_normal_,
                        "kaiming_uniform": nn.init.kaiming_uniform_, "kaiming_normal": nn.init.kaiming_normal_}
        if weight_init not in initializers:
            raise ValueError(f"Unsupported weight initialization: {weight_init}")
        for module in self.modules():
            if isinstance(module, nn.Linear):
                initializers[weight_init](module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @property
    def dtype_str(self) -> str:
        return "float64" if self._torch_dtype == torch.float64 else "float32"
