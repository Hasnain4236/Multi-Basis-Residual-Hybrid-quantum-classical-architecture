# Hybrid quantum-classical model.
#
# HybridPaper / HybridEnhanced now both take an optional `feature_extractor`
# (anything exposing .n_outputs and a forward(x) -> tensor), defaulting to
# building their own QuantumLayer(qmode). This lets the same two "head styles"
# (plain, matching base-paper/src/models/HybridQML.py -- vs regularised,
# matching the enhancement note's BatchNorm+GELU+Dropout head) be crossed with
# any of: paper's single-Z quantum layer, the enhanced multi-basis quantum
# layer, or a classical Random-Fourier-Features surrogate of matched output
# dimensionality -- which is what the ablation grid and the "is this really
# quantum" control both need.

import numpy as np
import torch
import torch.nn as nn
from qlayer import QuantumLayer


class RFFLayer(nn.Module):
    """Classical control: a *fixed* (non-trainable) random Fourier feature map
    z(x) = sqrt(2/D) * cos(x @ W + b), W ~ N(0, gamma^2), b ~ U(0, 2pi).
    Matches the quantum layer's output dimensionality exactly, so any AUC gap
    between this and the quantum layer isn't just "more/fewer features" --
    it isolates whether the specific quantum transform (entanglement,
    interference) is adding value beyond a generic nonlinear random
    expansion of the same size. Standard control in the QML-benchmarking
    literature (e.g. Bowles et al. 2024)."""

    def __init__(self, num_features, n_outputs, gamma=1.0, seed=0):
        super().__init__()
        self.n_outputs = n_outputs
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(num_features, n_outputs, generator=g) * gamma
        b = torch.rand(n_outputs, generator=g) * 2 * np.pi
        self.register_buffer('W', W)
        self.register_buffer('b', b)

    def forward(self, x):
        return np.sqrt(2.0 / self.n_outputs) * torch.cos(x @ self.W + self.b)


class FrozenMLPLayer(nn.Module):
    """Second classical control, requested alongside RFF so the "not
    quantum-specific" finding isn't an artifact of one particular fixed
    nonlinearity: a random-weight, non-trainable single-hidden-layer MLP
    (Linear -> tanh -> Linear), matched to the quantum layer's output
    dimensionality. Where RFF is a cosine-of-random-linear-combination
    feature map (closest in spirit to the RY/RZ encoding's trigonometric
    structure), this is a generic random nonlinear projection with no
    special relationship to the quantum circuit at all -- a different,
    independent way of asking whether "some fixed nonlinear map of the
    right size" is all that is needed to reproduce MBR-Hybrid's gain."""

    def __init__(self, num_features, n_outputs, hidden=32, seed=0):
        super().__init__()
        self.n_outputs = n_outputs
        g = torch.Generator().manual_seed(seed)
        W1 = torch.randn(num_features, hidden, generator=g) * np.sqrt(2.0 / num_features)
        b1 = torch.zeros(hidden)
        W2 = torch.randn(hidden, n_outputs, generator=g) * np.sqrt(2.0 / hidden)
        b2 = torch.zeros(n_outputs)
        self.register_buffer('W1', W1)
        self.register_buffer('b1', b1)
        self.register_buffer('W2', W2)
        self.register_buffer('b2', b2)

    def forward(self, x):
        h = torch.tanh(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2


class HybridPaper(nn.Module):
    """Faithful reproduction of base-paper/src/models/HybridQML.py's head
    (plain Linear->activation stack, no BN/Dropout), with a swappable feature
    extractor and optional skip connection for the ablation grid."""

    def __init__(self, num_qubits, num_features, hidden_units, hidden_layers, activation,
                 qmode='paper', skip_dim=0, feature_extractor=None):
        super().__init__()
        self.qlayer = feature_extractor or QuantumLayer(num_qubits, num_features, num_layers=1, mode=qmode)
        self.skip_dim = skip_dim

        in_dim = self.qlayer.n_outputs + (skip_dim or 0)
        layers = [nn.Linear(in_dim, hidden_units), activation]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_units, hidden_units), activation]
        layers.append(nn.Linear(hidden_units, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x, skip=None):
        qf = self.qlayer(x)
        if self.skip_dim and skip is not None:
            qf = torch.cat([qf, skip], dim=1)
        return self.head(qf)


class HybridEnhanced(nn.Module):
    """Regularised head (BatchNorm+GELU+Dropout) with a swappable feature
    extractor and optional skip connection for the ablation grid / RFF control."""

    def __init__(self, num_qubits, num_features, skip_dim, hidden=64, depth=2, p_drop=0.2, bn=True,
                 qmode='enhanced', feature_extractor=None):
        super().__init__()
        self.qlayer = feature_extractor or QuantumLayer(num_qubits, num_features, num_layers=1, mode=qmode)
        self.skip_dim = skip_dim

        def block(i, o):
            b_ = [nn.Linear(i, o)]
            if bn:
                b_.append(nn.BatchNorm1d(o))
            b_.append(nn.GELU())
            if p_drop:
                b_.append(nn.Dropout(p_drop))
            return b_

        in_dim = self.qlayer.n_outputs + (skip_dim or 0)
        L = block(in_dim, hidden)
        for _ in range(depth - 1):
            L += block(hidden, hidden)
        L.append(nn.Linear(hidden, 1))
        self.head = nn.Sequential(*L)

    def forward(self, x, skip=None):
        qf = self.qlayer(x)
        if self.skip_dim and skip is not None:
            qf = torch.cat([qf, skip], dim=1)
        return self.head(qf)
