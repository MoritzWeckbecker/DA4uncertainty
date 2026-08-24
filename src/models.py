"""
Shared model definitions.

MLP: a flat multi-layer perceptron with a named `classifier` head,
     compatible with DualXDA (which hooks into the last linear layer by name).
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Multi-layer perceptron.

    Parameters
    ----------
    in_features  : int          Input dimensionality (images are auto-flattened)
    hidden_dims  : list[int]    Width of each hidden layer
    num_classes  : int          Output dimensionality
    dropout      : float        Dropout probability (0 = disabled)

    Named modules
    -------------
    backbone   : Sequential of Linear → ReLU (→ Dropout) blocks
    classifier : final Linear layer   ← DualXDA hooks here
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int],
        num_classes: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        layers: list[nn.Module] = []
        dims = [in_features] + list(hidden_dims)
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(d_in, d_out))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

        self.backbone   = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dims[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        x = self.backbone(x)
        return self.classifier(x)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate activations (input to classifier)."""
        x = x.flatten(1)
        return self.backbone(x)
