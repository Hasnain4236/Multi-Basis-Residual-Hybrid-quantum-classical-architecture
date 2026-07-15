# myQLM verification harness.
#
# The training loop (train.py) uses PennyLane's default.qubit backprop
# simulator for speed (see qlayer.py docstring for why). This module builds
# the numerically identical circuit directly in Atos myQLM -- the emulator
# substituted for the paper's Qaptiva 802 appliance -- and is used to:
#   1. Cross-check expectation values against PennyLane on random parameters
#      (proves the two simulators agree to floating point precision).
#   2. Independently re-run the trained quantum layer's forward pass on the
#      test set through myQLM, so final reported quantum-feature outputs are
#      confirmed on myQLM rather than taken solely from the training backend.

import numpy as np
from qat.lang.AQASM import Program, RY, RZ, H
from qat.core import Observable, Term
from qat.qpus import get_default_qpu

from qlayer import feature_to_qubit_assignment

_QPU = get_default_qpu()


def _build_circuit(num_qubits, num_features, num_layers):
    assignment = feature_to_qubit_assignment(num_qubits, num_features)

    prog = Program()
    qbits = prog.qalloc(num_qubits)
    feat_vars = [prog.new_var(float, f'x{i}') for i in range(num_features)]
    w_ent_vars = [[prog.new_var(float, f'we{L}_{i}') for i in range(num_qubits - 1)]
                  for L in range(num_layers)]
    w_ry_vars = [[prog.new_var(float, f'wr{L}_{i}') for i in range(num_qubits)]
                 for L in range(num_layers)]

    for q in range(num_qubits):
        prog.apply(H, qbits[q])
    for (q, f_idx, axis) in assignment:
        gate = RY if axis == 'Y' else RZ
        prog.apply(gate(feat_vars[f_idx]), qbits[q])
    for L in range(num_layers):
        for i in range(num_qubits - 1):
            prog.apply(RZ(w_ent_vars[L][i]).ctrl(), qbits[i], qbits[i + 1])
        for i in range(num_qubits):
            prog.apply(RY(w_ry_vars[L][i]), qbits[i])

    circ = prog.to_circ()
    return circ, feat_vars, w_ent_vars, w_ry_vars


def _build_observables(num_qubits, mode):
    obs = []
    if mode == 'paper':
        for i in range(num_qubits):
            obs.append(Observable(num_qubits, pauli_terms=[Term(1.0, 'Z', [i])]))
    elif mode == 'enhanced':
        for basis in ('X', 'Y', 'Z'):
            for i in range(num_qubits):
                obs.append(Observable(num_qubits, pauli_terms=[Term(1.0, basis, [i])]))
        for i in range(num_qubits - 1):
            obs.append(Observable(num_qubits, pauli_terms=[Term(1.0, 'ZZ', [i, i + 1])]))
    else:
        raise ValueError(mode)
    return obs


class MyQLMQuantumLayer:
    """Forward-only myQLM re-implementation of qlayer.QuantumLayer, used purely
    for verification (no autograd needed -- weights come from a trained model)."""

    def __init__(self, num_qubits, num_features, num_layers, mode):
        self.num_qubits = num_qubits
        self.mode = mode
        self.circ, self.feat_vars, self.w_ent_vars, self.w_ry_vars = _build_circuit(
            num_qubits, num_features, num_layers)
        self.observables = _build_observables(num_qubits, mode)
        self.jobs = [self.circ.to_job(job_type='OBS', observable=o) for o in self.observables]

    def _binding(self, x, w_ent, w_ry):
        vals = {v.name: float(x[i]) for i, v in enumerate(self.feat_vars)}
        for L, row in enumerate(self.w_ent_vars):
            for i, v in enumerate(row):
                vals[v.name] = float(w_ent[L][i])
        for L, row in enumerate(self.w_ry_vars):
            for i, v in enumerate(row):
                vals[v.name] = float(w_ry[L][i])
        return vals

    def forward_one(self, x, w_ent, w_ry):
        vals = self._binding(x, w_ent, w_ry)
        out = np.empty(len(self.jobs), dtype=float)
        for k, job in enumerate(self.jobs):
            res = _QPU.submit(job(**vals))
            out[k] = res.value
        return out

    def forward(self, X, w_ent, w_ry):
        return np.stack([self.forward_one(x, w_ent, w_ry) for x in X], axis=0)


def cross_check(num_qubits, num_features, num_layers, mode, w_ent, w_ry, X, atol=1e-6):
    """Compare PennyLane's qlayer output against myQLM on the given samples.
    Returns (max_abs_diff, pennylane_out, myqlm_out)."""
    import torch
    from qlayer import QuantumLayer

    ql = QuantumLayer(num_qubits, num_features, num_layers, mode)
    with torch.no_grad():
        sd = dict(ql.qlayer.named_parameters())
        sd['w_ent'].copy_(torch.tensor(w_ent, dtype=sd['w_ent'].dtype))
        sd['w_ry'].copy_(torch.tensor(w_ry, dtype=sd['w_ry'].dtype))
        pl_out = ql(torch.tensor(X, dtype=torch.float32)).numpy()

    mql = MyQLMQuantumLayer(num_qubits, num_features, num_layers, mode)
    mq_out = mql.forward(X, w_ent, w_ry)

    max_diff = float(np.max(np.abs(pl_out - mq_out)))
    ok = max_diff < atol
    return ok, max_diff, pl_out, mq_out
