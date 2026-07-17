# Hardware calibration parameters from the base paper (Bravo-Montes et al.,
# 2026, Table 2), used for the calibrated-noise inference evaluation in
# qlayer.py's QuantumLayer.forward_noisy(). Three fidelity scenarios:
# BASELINE (current state-of-the-art), TARGET (near-term goal), DESIRED
# (~2x TARGET's error suppression).

CALIBRATION = {
    'BASELINE': {
        'single_qubit_error': 0.0004,
        'two_qubit_error': 0.003,
        'state_prep_error': 0.02,
        'measurement_error': 0.01,
    },
    'TARGET': {
        'single_qubit_error': 0.0002,
        'two_qubit_error': 0.0005,
        'state_prep_error': 0.01,
        'measurement_error': 0.005,
    },
    'DESIRED': {
        'single_qubit_error': 0.00012,
        'two_qubit_error': 0.00029,
        'state_prep_error': 0.00588,
        'measurement_error': 0.00294,
    },
}

SHOT_COUNT = 1024  # standard NISQ-realistic shot budget for the finite-shot evaluation
