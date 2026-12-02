# Closed-form classical evaluation of the base/MBR circuit (R1, "analytical
# structure of the circuit").
#
# Structure: H on every qubit, then single-qubit RY/RZ encoding rotations
# (product state), then a chain of CRZ gates (all diagonal, so they commute),
# then RY on every qubit. Hence:
#   * each qubit's pre-entangler state is a single-qubit density matrix
#     rho_q (O(#features on q) work);
#   * the CRZ chain only multiplies off-diagonal elements by phases that
#     depend on the computational-basis values of neighbouring qubits, whose
#     populations are untouched and independent;
#   * the reduced density matrix of qubit q (or of a neighbouring pair) after
#     the CRZ layer is therefore an elementwise product of rho_q (rho_q x rho_j)
#     with an O(1) phase factor per adjacent gate;
#   * the final RY layer is a local rotation.
# So all 3n single-qubit outputs and all n-1 <Z_i Z_i+1> outputs cost O(n)
# classical work. This script checks the formula against the PennyLane
# statevector simulation of the released circuit.

import os
import sys
import numpy as np
import pennylane as qml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from qlayer import feature_to_qubit_assignment, build_observables  # noqa: E402

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0 + 0j, -1.0])
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], complex)


def rz(t):
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])


def crz_phase(theta, c, t):
    """Phase angle of CRZ(theta) on basis state |c t>."""
    return 0.0 if c == 0 else (-theta / 2 if t == 0 else theta / 2)


def closed_form(x, w_ent, w_ry, n, nf):
    asg = feature_to_qubit_assignment(n, nf)
    rho = []
    for q in range(n):  # product state after H + encoding
        U = H.copy()
        for (qq, f, ax) in asg:
            if qq == q:
                U = (ry(x[f]) if ax == 'Y' else rz(x[f])) @ U
        psi = U[:, 0]
        rho.append(np.outer(psi, psi.conj()))
    pop = [np.real(np.diag(r)) for r in rho]

    def ext_factor(q, a, ap, exclude=()):
        """Phase factor on rho_q[a, ap] from CRZ gates to neighbours not in exclude."""
        f = 1.0 + 0j
        for k in (q - 1, q + 1):
            if k < 0 or k >= n or k in exclude:
                continue
            g = w_ent[min(q, k)]
            s = 0j
            for v in (0, 1):
                if k < q:  # k is control, q is target
                    s += pop[k][v] * np.exp(1j * (crz_phase(g, v, a) - crz_phase(g, v, ap)))
                else:      # q is control, k is target
                    s += pop[k][v] * np.exp(1j * (crz_phase(g, a, v) - crz_phase(g, ap, v)))
            f *= s
        return f

    out_single = {}
    for q in range(n):
        r = np.array([[rho[q][a, ap] * ext_factor(q, a, ap) for ap in (0, 1)] for a in (0, 1)])
        R = ry(w_ry[q])
        r = R @ r @ R.conj().T
        out_single[q] = [np.real(np.trace(r @ P)) for P in (X, Y, Z)]

    zz = []
    for i in range(n - 1):
        j = i + 1
        r2 = np.zeros((4, 4), complex)
        for a in (0, 1):
            for b in (0, 1):
                for ap in (0, 1):
                    for bp in (0, 1):
                        val = rho[i][a, ap] * rho[j][b, bp]
                        val *= np.exp(1j * (crz_phase(w_ent[i], a, b) - crz_phase(w_ent[i], ap, bp)))
                        val *= ext_factor(i, a, ap, exclude=(j,)) * ext_factor(j, b, bp, exclude=(i,))
                        r2[2 * a + b, 2 * ap + bp] = val
        R = np.kron(ry(w_ry[i]), ry(w_ry[j]))
        r2 = R @ r2 @ R.conj().T
        zz.append(np.real(np.trace(r2 @ np.kron(Z, Z))))

    # same ordering as build_observables(mode='enhanced'): X..., Y..., Z..., ZZ...
    return np.array([out_single[q][b] for b in range(3) for q in range(n)] + zz)


def statevector(x, w_ent, w_ry, n, nf):
    asg = feature_to_qubit_assignment(n, nf)
    obs = build_observables(n, 'enhanced')
    dev = qml.device('default.qubit', wires=n)

    @qml.qnode(dev)
    def c():
        for q in range(n):
            qml.Hadamard(wires=q)
        for (q, f, ax) in asg:
            (qml.RY if ax == 'Y' else qml.RZ)(x[f], wires=q)
        for i in range(n - 1):
            qml.CRZ(w_ent[i], wires=[i, i + 1])
        for i in range(n):
            qml.RY(w_ry[i], wires=i)
        return [qml.expval(o) for o in obs]
    return np.array(c(), float)


if __name__ == '__main__':
    rng = np.random.RandomState(0)
    worst = 0.0
    for (n, nf) in [(2, 5), (3, 6), (4, 18), (4, 30), (6, 30), (8, 30)]:
        for _ in range(50):
            x = rng.uniform(-np.pi, np.pi, nf)
            we, wr = rng.uniform(-np.pi, np.pi, n - 1), rng.uniform(-np.pi, np.pi, n)
            e = np.max(np.abs(closed_form(x, we, wr, n, nf) - statevector(x, we, wr, n, nf)))
            worst = max(worst, e)
        print(f'n={n} d={nf}: max |closed form - statevector| over 50 random inputs = {worst:.2e}')
