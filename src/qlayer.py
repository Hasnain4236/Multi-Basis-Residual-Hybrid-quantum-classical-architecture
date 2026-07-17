# Quantum layer: reproduces the base paper's circuit family (Hadamard init ->
# parametric RY/RZ feature map -> CRZ/RY variational ansatz) exactly, with a
# switch between the paper's single-Pauli-Z measurement and the enhanced
# multi-basis (X/Y/Z + neighbour ZZ) measurement.
#
# Training uses PennyLane's default.qubit device with diff_method='backprop':
# an exact statevector simulation that is numerically identical to a noiseless
# myQLM CLinalg run of the same gate sequence, just natively differentiable
# and fast enough for multi-seed training. Correctness against myQLM is
# checked explicitly in myqlm_verify.py.

import numpy as np
import torch
import torch.nn as nn
import pennylane as qml


def feature_to_qubit_assignment(num_qubits, num_features):
    """
    Reproduces QuantumVQC.parametric_feature_map's feature-to-qubit mapping
    for the num_features > num_qubits case (the only case that occurs for
    GBSG/SEER/WDBC at the qubit counts used here).

    Returns a list of (qubit, feature_idx, axis) triples in application order,
    where axis is 'Y' or 'Z'.
    """
    assert num_features >= num_qubits, "case not needed for this study"
    min_per_q, extra = divmod(num_features, num_qubits)
    assignment = []
    feature_idx = 0
    for q in range(num_qubits):
        cnt = min_per_q + (1 if q < extra else 0)
        for i in range(cnt):
            axis = 'Y' if i % 2 == 0 else 'Z'
            assignment.append((q, feature_idx, axis))
            feature_idx += 1
    return assignment


def build_observables(num_qubits, mode):
    """
    mode == 'paper':    single Pauli-Z per qubit -> n observables
    mode == 'enhanced': <X_i>,<Y_i>,<Z_i> per qubit + <Z_i Z_i+1> neighbours
                         -> 3n + (n-1) observables
    """
    obs = []
    if mode == 'paper':
        for i in range(num_qubits):
            obs.append(qml.PauliZ(i))
    elif mode == 'enhanced':
        for basis in ('X', 'Y', 'Z'):
            P = {'X': qml.PauliX, 'Y': qml.PauliY, 'Z': qml.PauliZ}[basis]
            for i in range(num_qubits):
                obs.append(P(i))
        for i in range(num_qubits - 1):
            obs.append(qml.PauliZ(i) @ qml.PauliZ(i + 1))
    else:
        raise ValueError(mode)
    return obs


class QuantumLayer(nn.Module):
    """
    Drop-in torch.nn.Module wrapping a PennyLane TorchLayer that reproduces
    the base paper's circuit (see src/models/QuantumVQC.py in base-paper/):
      - Hadamard init on every qubit
      - parametric RY/RZ feature encoding (paper's feature-to-qubit mapping)
      - L layers of [CRZ entangling chain, trainable RY rotations]
      - measurement: 'paper' -> n x <Z>, 'enhanced' -> (3n+n-1) multi-basis
    Weight init is spread over [-pi, pi] for the enhanced mode (matches the
    enhancement note's training upgrade); the paper mode keeps PennyLane's
    default near-zero init to faithfully reproduce the base paper.
    """

    def __init__(self, num_qubits, num_features, num_layers=1, mode='paper'):
        super().__init__()
        assert mode in ('paper', 'enhanced')
        self.num_qubits = num_qubits
        self.num_features = num_features
        self.num_layers = num_layers
        self.mode = mode
        self.assignment = feature_to_qubit_assignment(num_qubits, num_features)
        self.observables = build_observables(num_qubits, mode)
        self.n_outputs = len(self.observables)

        dev = qml.device('default.qubit', wires=num_qubits)

        assignment = self.assignment

        def encode(x):
            for (q, f_idx, axis) in assignment:
                if axis == 'Y':
                    qml.RY(x[..., f_idx], wires=q)
                else:
                    qml.RZ(x[..., f_idx], wires=q)

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def circuit(inputs, w_ent, w_ry):
            for q in range(num_qubits):
                qml.Hadamard(wires=q)
            encode(inputs)
            for L in range(num_layers):
                for i in range(num_qubits - 1):
                    qml.CRZ(w_ent[L][i], wires=[i, i + 1])
                for i in range(num_qubits):
                    qml.RY(w_ry[L][i], wires=i)
            return [qml.expval(o) for o in self.observables]

        weight_shapes = {
            'w_ent': (num_layers, num_qubits - 1),
            'w_ry': (num_layers, num_qubits),
        }

        if mode == 'enhanced':
            init_method = {
                'w_ent': lambda t: nn.init.uniform_(t, -np.pi, np.pi),
                'w_ry': lambda t: nn.init.uniform_(t, -np.pi, np.pi),
            }
        else:
            # Matches Qiskit EstimatorQNN's default TorchConnector init:
            # uniform in [0, 2*pi), the qiskit-machine-learning default.
            init_method = {
                'w_ent': lambda t: nn.init.uniform_(t, 0, 2 * np.pi),
                'w_ry': lambda t: nn.init.uniform_(t, 0, 2 * np.pi),
            }

        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes, init_method=init_method)

    def forward(self, x):
        out = self.qlayer(x)
        if out.dtype != torch.float32:
            out = out.to(torch.float32)
        return out

    def get_weights(self):
        """Return (w_ent, w_ry) as numpy arrays, e.g. for myQLM verification."""
        sd = dict(self.qlayer.named_parameters())
        return sd['w_ent'].detach().numpy(), sd['w_ry'].detach().numpy()

    # ---------------------------------------------------------------
    # Post-hoc, eval-only re-execution of the SAME trained circuit under
    # finite-shot sampling and/or calibrated hardware noise (SPAM +
    # depolarizing, at the base paper's own BASELINE/TARGET/DESIRED
    # calibration levels). Training stays exact/noiseless (Section 4.4);
    # these are inference-time robustness checks on already-trained
    # weights, not retraining under noise.
    def _encode_into(self, prog_apply, x):
        for (q, f_idx, axis) in self.assignment:
            if axis == 'Y':
                prog_apply(qml.RY, x[f_idx], q)
            else:
                prog_apply(qml.RZ, x[f_idx], q)

    def forward_shots(self, X, shots=1024, seed=0):
        """Finite-shot expectation-value estimates, current trained weights,
        one sample at a time (X: numpy array [n_samples, n_features])."""
        w_ent, w_ry = self.get_weights()
        dev = qml.device('default.qubit', wires=self.num_qubits, shots=shots, seed=seed)
        num_qubits, num_layers, observables = self.num_qubits, self.num_layers, self.observables
        assignment = self.assignment

        @qml.qnode(dev)
        def circuit(x, w_ent, w_ry):
            for q in range(num_qubits):
                qml.Hadamard(wires=q)
            for (q, f_idx, axis) in assignment:
                (qml.RY if axis == 'Y' else qml.RZ)(x[f_idx], wires=q)
            for L in range(num_layers):
                for i in range(num_qubits - 1):
                    qml.CRZ(w_ent[L][i], wires=[i, i + 1])
                for i in range(num_qubits):
                    qml.RY(w_ry[L][i], wires=i)
            return [qml.expval(o) for o in observables]

        out = np.stack([np.array(circuit(x, w_ent, w_ry), dtype=float) for x in X], axis=0)
        return out

    def forward_noisy(self, X, calibration):
        """Exact (infinite-shot) expectation values under calibrated SPAM +
        depolarizing noise. calibration: dict with keys single_qubit_error,
        two_qubit_error, state_prep_error, measurement_error (base paper's
        Table 2 values). Modeling choices (documented for transparency):
        state-prep error as a per-qubit bit-flip applied before Hadamard
        init; single-qubit depolarizing channel after every RY/RZ; two-qubit
        depolarizing applied to both qubits after every CRZ (standard
        gate-level approximation to the full 2-qubit depolarizing channel);
        measurement error as a per-qubit bit-flip immediately before
        measurement."""
        w_ent, w_ry = self.get_weights()
        dev = qml.device('default.mixed', wires=self.num_qubits)
        num_qubits, num_layers, observables = self.num_qubits, self.num_layers, self.observables
        assignment = self.assignment
        p1, p2 = calibration['single_qubit_error'], calibration['two_qubit_error']
        p_init, p_meas = calibration['state_prep_error'], calibration['measurement_error']

        @qml.qnode(dev)
        def circuit(x, w_ent, w_ry):
            for q in range(num_qubits):
                qml.BitFlip(p_init, wires=q)
                qml.Hadamard(wires=q)
                qml.DepolarizingChannel(p1, wires=q)
            for (q, f_idx, axis) in assignment:
                (qml.RY if axis == 'Y' else qml.RZ)(x[f_idx], wires=q)
                qml.DepolarizingChannel(p1, wires=q)
            for L in range(num_layers):
                for i in range(num_qubits - 1):
                    qml.CRZ(w_ent[L][i], wires=[i, i + 1])
                    qml.DepolarizingChannel(p2, wires=i)
                    qml.DepolarizingChannel(p2, wires=i + 1)
                for i in range(num_qubits):
                    qml.RY(w_ry[L][i], wires=i)
                    qml.DepolarizingChannel(p1, wires=i)
            for q in range(num_qubits):
                qml.BitFlip(p_meas, wires=q)
            return [qml.expval(o) for o in observables]

        out = np.stack([np.array(circuit(x, w_ent, w_ry), dtype=float) for x in X], axis=0)
        return out
