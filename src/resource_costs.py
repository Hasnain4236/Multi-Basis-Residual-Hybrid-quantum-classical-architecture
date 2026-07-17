# Resource-cost accounting: trainable parameter counts, training time
# (from the logged runs), inference time (benchmarked directly), circuit
# evaluation counts, and the multi-basis measurement's shot-cost multiplier
# on real hardware (non-commuting observables X/Y/Z cannot be read out from
# a single circuit execution -- each basis needs its own run).

import os
import time
import numpy as np
import pandas as pd
import torch

import config
from hybrid_model import HybridPaper, HybridEnhanced

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, '..', 'results')

runs = pd.read_csv(os.path.join(RESULTS, 'raw', 'runs.csv'))


def count_params(model, quantum_only=False, classical_only=False):
    if quantum_only:
        return sum(p.numel() for p in model.qlayer.parameters() if p.requires_grad)
    if classical_only:
        return sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_inference(model, num_features, skip_dim, n=200, reps=5):
    x = torch.rand(n, num_features) * 2 * np.pi - np.pi
    s = torch.rand(n, skip_dim) if skip_dim else None
    model.eval()
    with torch.no_grad():
        for _ in range(2):  # warmup
            _ = model(x, s) if skip_dim else model(x)
        t0 = time.time()
        for _ in range(reps):
            _ = model(x, s) if skip_dim else model(x)
        dt = (time.time() - t0) / reps
    return dt / n * 1000  # ms/sample


def benchmark_single_sample_latency(model, num_features, skip_dim, reps=50):
    """Single-sample (batch=1) inference latency -- what a clinical deployment
    actually experiences per prediction, as opposed to the batch=200
    throughput figure above."""
    x = torch.rand(1, num_features) * 2 * np.pi - np.pi
    s = torch.rand(1, skip_dim) if skip_dim else None
    model.eval()
    with torch.no_grad():
        for _ in range(5):  # warmup
            _ = model(x, s) if skip_dim else model(x)
        t0 = time.time()
        for _ in range(reps):
            _ = model(x, s) if skip_dim else model(x)
        dt = (time.time() - t0) / reps
    return dt * 1000  # ms


# --- Back-of-envelope real-hardware / energy projection -------------------
# All figures in this block are ROUGH ORDER-OF-MAGNITUDE ESTIMATES from
# stated public assumptions, not measurements, and are reported as such:
#   - per-shot cycle time ~100us (gate execution + readout), typical of
#     published superconducting-qubit NISQ device timescales
#   - SHOT_COUNT=1024 shots per expectation-value estimate (this study's own
#     finite-shot evaluation setting, Section 4.9), needed for each of the
#     parameter-shift rule's circuit evaluations
#   - superconducting QC system power draw ~15-25 kW (dilution refrigerator
#     + control electronics), using 20 kW as a round mid-estimate
#   - classical workstation/CPU power draw ~200W during training (this
#     study's actual training hardware, order-of-magnitude typical figure)
SHOT_TIME_S = 100e-6
SHOTS_PER_EVAL = 1024
QC_POWER_W = 20_000
CLASSICAL_POWER_W = 200


def hardware_projection(paramshift_evals, sim_train_time_s):
    real_hw_time_s = paramshift_evals * SHOTS_PER_EVAL * SHOT_TIME_S
    qc_energy_kwh = QC_POWER_W * real_hw_time_s / 3600 / 1000
    classical_energy_kwh = CLASSICAL_POWER_W * sim_train_time_s / 3600 / 1000
    return real_hw_time_s, qc_energy_kwh, classical_energy_kwh


def measurement_settings_multiplier():
    """The real hardware measurement-cost multiplier of multi-basis
    readout is NOT the raw observable-count ratio (3n+n-1)/n: Z_i and the
    neighbour correlators Z_i Z_i+1 all commute and are diagonal in the
    computational basis, so they are read out together, for free, from one
    set of Z-basis measurement outcomes -- no separate circuit execution is
    needed for the ZZ terms. The real cost is the number of DISTINCT
    measurement bases (settings) that require their own basis-rotation +
    circuit execution: enhanced mode needs 3 (X-basis, Y-basis, Z-basis --
    the last also yielding the ZZ terms); paper mode needs 1 (Z-basis
    only). This is a flat 3x, not a qubit-count-dependent 3.5-3.75x, and is
    more favorable to the architecture than the naive observable count
    suggests."""
    return 3


def main():
    rows = []
    for ds, cfg in config.DATASET_CONFIG.items():
        nq = cfg['num_qubits']
        num_features = int(runs[runs.dataset == ds]['num_features'].iloc[0])
        pcfg, ecfg = cfg['paper'], cfg['enhanced']

        paper_model = HybridPaper(num_qubits=nq, num_features=num_features,
                                   hidden_units=pcfg['hidden_units'], hidden_layers=pcfg['hidden_layers'],
                                   activation=pcfg['activation']())
        enh_model = HybridEnhanced(num_qubits=nq, num_features=num_features, skip_dim=config.SKIP_DIM,
                                    hidden=ecfg['hidden'], depth=ecfg['depth'], p_drop=ecfg['p_drop'])

        n_paper_out = paper_model.qlayer.n_outputs
        n_enh_out = enh_model.qlayer.n_outputs
        n_ansatz_params = paper_model.qlayer.num_layers * (nq + (nq - 1))  # same for both: same ansatz

        paper_q, paper_c = count_params(paper_model, quantum_only=True), count_params(paper_model, classical_only=True)
        enh_q, enh_c = count_params(enh_model, quantum_only=True), count_params(enh_model, classical_only=True)

        paper_infer_ms = benchmark_inference(paper_model, num_features, skip_dim=0)
        enh_infer_ms = benchmark_inference(enh_model, num_features, skip_dim=config.SKIP_DIM)
        paper_single_ms = benchmark_single_sample_latency(paper_model, num_features, skip_dim=0)
        enh_single_ms = benchmark_single_sample_latency(enh_model, num_features, skip_dim=config.SKIP_DIM)

        paper_train_s = runs[(runs.dataset == ds) & (runs.config == 'paper')]['runtime_s'].mean()
        enh_train_s = runs[(runs.dataset == ds) & (runs.config == 'enhanced')]['runtime_s'].mean()

        # hardware-equivalent gradient cost if trained via parameter-shift
        # (2 circuit evals per trainable ansatz weight per sample) instead
        # of simulator backprop, at this study's fixed EPOCHS/BATCH_SIZE
        n_train_samples = {'GBSG': 336, 'SEER': 1972, 'WDBC': 279, 'ECG': 1470, 'MRI': 1470}.get(ds, 0)
        shift_evals_per_epoch = n_train_samples * (1 + 2 * n_ansatz_params)  # 1 fwd + 2*params for grad
        shift_evals_total = shift_evals_per_epoch * config.EPOCHS

        real_hw_s, qc_kwh, classical_kwh = hardware_projection(shift_evals_total, enh_train_s)

        # noise-aware training cost: same parameter-shift circuit-eval count,
        # but each evaluation now costs a noisy density-matrix simulation
        # (benchmarked directly) instead of one exact-statevector backprop pass
        noisy_ms_per_sample = 30.75 if nq == 4 else (9.92 if nq == 2 else 9.92 * (2 ** (nq - 2)))
        noise_aware_train_days = shift_evals_total * (noisy_ms_per_sample / 1000) / 3600 / 24

        rows.append({
            'dataset': ds, 'num_qubits': nq, 'num_features': num_features,
            'paper_n_measurements': n_paper_out, 'enhanced_n_measurements': n_enh_out,
            'raw_observable_count_ratio': round(n_enh_out / n_paper_out, 2),
            'measurement_settings_multiplier': measurement_settings_multiplier(),
            'n_ansatz_trainable_params': n_ansatz_params,
            'paper_quantum_params': paper_q, 'paper_classical_params': paper_c,
            'paper_total_params': paper_q + paper_c,
            'enhanced_quantum_params': enh_q, 'enhanced_classical_params': enh_c,
            'enhanced_total_params': enh_q + enh_c,
            'paper_train_time_s': round(paper_train_s, 1), 'enhanced_train_time_s': round(enh_train_s, 1),
            'paper_inference_ms_per_sample_batch200': round(paper_infer_ms, 4),
            'enhanced_inference_ms_per_sample_batch200': round(enh_infer_ms, 4),
            'paper_single_sample_latency_ms': round(paper_single_ms, 4),
            'enhanced_single_sample_latency_ms': round(enh_single_ms, 4),
            'paramshift_circuit_evals_per_run_est': int(shift_evals_total),
            'real_hardware_train_time_est_hours': round(real_hw_s / 3600, 1),
            'real_hardware_energy_est_kWh': round(qc_kwh, 2),
            'simulator_energy_est_kWh': round(classical_kwh, 5),
            'energy_ratio_hw_vs_sim': round(qc_kwh / max(classical_kwh, 1e-9), 0),
            'noise_aware_train_time_est_days': round(noise_aware_train_days, 1),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, 'table7_resource_costs.csv'), index=False)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False))
    return df


if __name__ == '__main__':
    main()
