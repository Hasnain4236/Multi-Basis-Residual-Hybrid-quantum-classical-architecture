# Feature extractors added for the IEEE Access revision (Reviewer 1).
#
# Every class exposes .n_outputs and forward(x) -> (batch, n_outputs), so it
# drops into HybridPaper / HybridEnhanced via `feature_extractor=` exactly
# like the existing RFFLayer / FrozenMLPLayer controls.
#
#   EmptyLayer           residual-only model (z = r), R1 major 1(a)
#   QuantumLayerX        'product'        : original circuit with the CRZ layer
#                                           removed (product state), R1 1(c)
#                        'reupload'       : data re-uploading, L layers of
#                                           [encode -> RY,RZ -> CNOT chain],
#                                           i.e. entanglers BETWEEN encoding
#                                           layers (not trivially simulable
#                                           in closed form), R1 "analytical
#                                           structure" point
#                        'reupload_noent' : same, CNOTs removed (product-state
#                                           control for the re-uploading model)
#   SpectralRFF          spectrum-matched random Fourier features: integer
#                        frequencies in {-K..K} (K = number of times each
#                        feature is encoded), matching the circuit's Fourier
#                        spectrum (Landman et al.), R1 1(e)
#   TrainableRFF         RFF with W and b trained end to end, R1 1(d)
#   TrainablePhaseMap    spectrum-matched cosine map, W frozen, only the m
#                        phases trained (parameter count of the same order as
#                        the 2n-1 circuit parameters), R1 1(d)

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import pennylane as qml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from qlayer import feature_to_qubit_assignment, build_observables  # noqa: E402


def mb_dim(num_qubits):
    return 4 * num_qubits - 1


class EmptyLayer(nn.Module):
    n_outputs = 0

    def forward(self, x):
        return x.new_zeros((x.shape[0], 0))


class QuantumLayerX(nn.Module):
    def __init__(self, num_qubits, num_features, variant, readout='MB', layers=3):
        super().__init__()
        assert variant in ('product', 'reupload', 'reupload_noent')
        n = num_qubits
        self.variant, self.layers, self.num_qubits = variant, layers, n
        assignment = feature_to_qubit_assignment(n, num_features)
        observables = build_observables(n, 'enhanced' if readout == 'MB' else 'paper')
        self.n_outputs = len(observables)
        dev = qml.device('default.qubit', wires=n)

        def encode(x):
            for (q, f, axis) in assignment:
                (qml.RY if axis == 'Y' else qml.RZ)(x[..., f], wires=q)

        if variant == 'product':
            shapes = {'w_ry': (n,)}

            @qml.qnode(dev, interface='torch', diff_method='backprop')
            def circuit(inputs, w_ry):
                for q in range(n):
                    qml.Hadamard(wires=q)
                encode(inputs)
                for i in range(n):
                    qml.RY(w_ry[i], wires=i)
                return [qml.expval(o) for o in observables]
        else:
            entangle = variant == 'reupload'
            shapes = {'w_rot': (layers, n, 2), 'w_out': (n,)}

            @qml.qnode(dev, interface='torch', diff_method='backprop')
            def circuit(inputs, w_rot, w_out):
                for q in range(n):
                    qml.Hadamard(wires=q)
                for l in range(layers):
                    encode(inputs)
                    for i in range(n):
                        qml.RY(w_rot[l, i, 0], wires=i)
                        qml.RZ(w_rot[l, i, 1], wires=i)
                    if entangle:
                        for i in range(n - 1):
                            qml.CNOT(wires=[i, i + 1])
                for i in range(n):
                    qml.RY(w_out[i], wires=i)
                return [qml.expval(o) for o in observables]

        init = {k: (lambda t: nn.init.uniform_(t, -np.pi, np.pi)) for k in shapes}
        self.qlayer = qml.qnn.TorchLayer(circuit, shapes, init_method=init)

    def forward(self, x):
        return self.qlayer(x).to(torch.float32)


def _spectral_W(num_features, n_outputs, K, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-K, K + 1, (num_features, n_outputs), generator=g).float()


class SpectralRFF(nn.Module):
    def __init__(self, num_features, n_outputs, K=1, seed=0):
        super().__init__()
        self.n_outputs = n_outputs
        g = torch.Generator().manual_seed(seed + 7919)
        self.register_buffer('W', _spectral_W(num_features, n_outputs, K, seed))
        self.register_buffer('b', torch.rand(n_outputs, generator=g) * 2 * np.pi)

    def forward(self, x):
        return np.sqrt(2.0 / self.n_outputs) * torch.cos(x @ self.W + self.b)


class TrainableRFF(nn.Module):
    def __init__(self, num_features, n_outputs, gamma=1.0, seed=0):
        super().__init__()
        self.n_outputs = n_outputs
        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(torch.randn(num_features, n_outputs, generator=g) * gamma)
        self.b = nn.Parameter(torch.rand(n_outputs, generator=g) * 2 * np.pi)

    def forward(self, x):
        return np.sqrt(2.0 / self.n_outputs) * torch.cos(x @ self.W + self.b)


class TrainablePhaseMap(nn.Module):
    def __init__(self, num_features, n_outputs, K=1, seed=0):
        super().__init__()
        self.n_outputs = n_outputs
        g = torch.Generator().manual_seed(seed + 7919)
        self.register_buffer('W', _spectral_W(num_features, n_outputs, K, seed))
        self.b = nn.Parameter(torch.rand(n_outputs, generator=g) * 2 * np.pi)

    def forward(self, x):
        return np.sqrt(2.0 / self.n_outputs) * torch.cos(x @ self.W + self.b)
