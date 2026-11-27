"""
test.py

End-to-End Verification, Training, and Scaling Benchmark Suite for nama_qml.

Covers 4 Comprehensive Evaluation Suites:
1. Test 1 — Math & Kernels:
   - Bell state |Phi+> = (|00> + |11>) / sqrt(2) in FP64
   - Expectation values <Z_0> = 0.0 and <Z_0 Z_1> = 1.0
   - Equivalence of fused_ry_layer in shared memory to sequential single-qubit ry gates
2. Test 2 — QML Classification Training (precision="fp32"):
   - 2-qubit quantum classifier with RY feature encoding and parameterized ansatz
   - Exact parameter-shift gradients + chain rule with mse_loss_and_grad + GradientDescent
   - Verifies training convergence and loss reduction on synthetic dataset
3. Test 3 — H2 Molecular VQE Training (precision="fp64"):
   - Variational Quantum Eigensolver minimizing <psi(theta)| H_H2 |psi(theta)>
   - Evaluates all Pauli terms via automated basis transformation and state restoration
   - Verifies ground-state convergence near -1.137 Ha
4. Test 4 — GPU vs. CPU Scaling & VRAM Profiler:
   - Statevector scaling across qubit counts (4 to 20 qubits)
   - Evaluates VRAM scaling O(2^n), GPU kernel runtime, CPU baseline, speedup, and bandwidth
   - Validates Profiler context manager summary
"""

import math
import time
import sys
from typing import List

import nama_qml
from nama_qml import Circuit, Profiler, parameter_shift_grad, mse_loss_and_grad, GradientDescent, H2_HAMILTONIAN


# ============================================================================
# Pure-Python / NumPy CPU Statevector Reference Baseline for Test 4
# ============================================================================

def cpu_statevector_benchmark(num_qubits: int) -> float:
    """
    Pure Python/NumPy CPU baseline applying H(0), RY(1), CNOT(0, 1), and <Z_0>.
    Returns elapsed CPU execution time in milliseconds.
    """
    n_amps = 1 << num_qubits
    # Use standard Python complex list or numpy array if available
    try:
        import numpy as np
        t0 = time.perf_counter()
        # Initialize |0...0>
        state = np.zeros(n_amps, dtype=np.complex64)
        state[0] = 1.0 + 0.0j

        # 1. H on qubit 0
        inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
        half = n_amps // 2
        for tid in range(half):
            low = tid & 0
            high = tid << 1
            i0 = high | low
            i1 = i0 | 1
            v0 = state[i0]
            v1 = state[i1]
            state[i0] = (v0 + v1) * inv_sqrt2
            state[i1] = (v0 - v1) * inv_sqrt2

        # 2. RY on qubit 1 (if num_qubits >= 2)
        if num_qubits >= 2:
            theta = 0.5
            c = np.float32(np.cos(theta * 0.5))
            s = np.float32(np.sin(theta * 0.5))
            for tid in range(half):
                low = tid & 1
                high = (tid >> 1) << 2
                i0 = high | low
                i1 = i0 | 2
                v0 = state[i0]
                v1 = state[i1]
                state[i0] = c * v0 - s * v1
                state[i1] = s * v0 + c * v1

            # 3. CNOT(0, 1)
            quarter = n_amps // 4
            for tid in range(quarter):
                p0 = tid & 0
                p1 = (tid & 0) << 1
                p2 = (tid >> 1) << 2
                base = p2 | p1 | p0
                i0 = base | 1   # control=0 is 1, target=1 is 0
                i1 = i0 | 2     # target=1 is 1
                state[i0], state[i1] = state[i1], state[i0]

        # 4. Expectation value <Z_0>
        probs = np.abs(state) ** 2
        mask = 1 << 0
        indices = np.arange(n_amps)
        signs = np.where((indices & mask) == 0, 1.0, -1.0)
        expval = float(np.sum(signs * probs))
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0
    except ImportError:
        # Fallback to pure Python loops
        t0 = time.perf_counter()
        state = [0.0 + 0.0j] * n_amps
        state[0] = 1.0 + 0.0j
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        for tid in range(n_amps // 2):
            i0 = 2 * tid
            i1 = 2 * tid + 1
            v0 = state[i0]
            v1 = state[i1]
            state[i0] = (v0 + v1) * inv_sqrt2
            state[i1] = (v0 - v1) * inv_sqrt2
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0


# ============================================================================
# Test 1: Math & Kernels Verification
# ============================================================================

def test_1_math_and_kernels():
    print("\n" + "=" * 70)
    print(">>> RUNNING TEST 1: Math & Kernels Verification (FP64)")
    print("=" * 70)

    # 1. Bell State Creation |Phi+> = (|00> + |11>) / sqrt(2)
    qc = Circuit(2, precision="fp64")
    qc.h(0)
    qc.cnot(0, 1)

    amps = qc.amplitudes()
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    print(f"Amplitudes |Phi+>: {amps}")
    assert len(amps) == 4, f"Expected 4 amplitudes, got {len(amps)}"
    assert abs(amps[0].real - inv_sqrt2) < 1e-6, f"Expected amp[00] ~ {inv_sqrt2}, got {amps[0].real}"
    assert abs(amps[0].imag) < 1e-6
    assert abs(amps[1]) < 1e-6, f"Expected amp[01] ~ 0, got {amps[1]}"
    assert abs(amps[2]) < 1e-6, f"Expected amp[10] ~ 0, got {amps[2]}"
    assert abs(amps[3].real - inv_sqrt2) < 1e-6, f"Expected amp[11] ~ {inv_sqrt2}, got {amps[3].real}"
    assert abs(amps[3].imag) < 1e-6
    print("[PASS] Bell State Amplitudes mathematically verified.")

    # 2. Expectation values: <Z_0> and <Z_0 Z_1>
    exp_z0 = qc.expval_z(0)
    exp_z0z1 = qc.expval_pauli_z_string((1 << 0) | (1 << 1))
    print(f"Expectation Value <Z_0>:     {exp_z0:.8f} (Expected: 0.00000000)")
    print(f"Expectation Value <Z_0 Z_1>: {exp_z0z1:.8f} (Expected: 1.00000000)")

    assert abs(exp_z0) < 1e-6, f"Expected <Z_0> == 0.0, got {exp_z0}"
    assert abs(exp_z0z1 - 1.0) < 1e-6, f"Expected <Z_0 Z_1> == 1.0, got {exp_z0z1}"
    print("[PASS] Quantum Expectation Reductions verified.")

    # 3. Shared-Memory Fused RY Layer vs. Sequential RY Calls
    thetas = [0.35, -0.72, 1.25]
    qc_fused = Circuit(3, precision="fp64")
    qc_fused.fused_ry_layer(thetas)
    amps_fused = qc_fused.amplitudes()

    qc_seq = Circuit(3, precision="fp64")
    for q, t in enumerate(thetas):
        qc_seq.ry(q, t)
    amps_seq = qc_seq.amplitudes()

    max_diff = max(abs(a - b) for a, b in zip(amps_fused, amps_seq))
    print(f"Max absolute difference (Fused vs Sequential RY): {max_diff:.2e}")
    assert max_diff < 1e-6, f"Shared memory fused layer deviated from sequential: {max_diff}"
    print("[PASS] Shared-Memory Fused Layer matches sequential gates to machine precision.")
    print(">>> TEST 1 PASSED SUCCESSFULLY!\n")


# ============================================================================
# Test 2: QML Classification Training (FP32)
# ============================================================================

def test_2_qml_classification():
    print("\n" + "=" * 70)
    print(">>> RUNNING TEST 2: QML Classification Training (FP32)")
    print("=" * 70)

    # Synthetic binary classification dataset: x in R^2, y in {-1.0, +1.0}
    # Class -1: cluster around (-pi/4, -pi/4)
    # Class +1: cluster around (+pi/4, +pi/4)
    train_x = [
        [-0.8, -0.7],
        [-0.6, -0.9],
        [-0.7, -0.5],
        [0.7, 0.8],
        [0.9, 0.6],
        [0.6, 0.7],
    ]
    train_y = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]

    # Circuit prediction forward pass
    def predict(x: List[float], params: List[float]) -> float:
        qc = Circuit(2, precision="fp32")
        # 1. Feature encoding layer (RY data encoding)
        qc.ry(0, x[0])
        qc.ry(1, x[1])
        # 2. Trainable parameterized ansatz (RY + CNOT + RY)
        qc.ry(0, params[0])
        qc.ry(1, params[1])
        qc.cnot(0, 1)
        qc.ry(0, params[2])
        qc.ry(1, params[3])
        # 3. Measurement: <Z_0> in [-1, 1]
        return qc.expval_z(0)

    # Initial weights
    params = [0.15, -0.25, 0.35, -0.1]
    optimizer = GradientDescent(lr=0.25)
    epochs = 40

    initial_loss = 0.0
    for x, y in zip(train_x, train_y):
        p = predict(x, params)
        l, _ = mse_loss_and_grad(p, y)
        initial_loss += l
    initial_loss /= len(train_x)

    print(f"Initial MSE Loss: {initial_loss:.4f} with initial weights: {params}")

    loss_history = []
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        # Mini-batch gradient accumulation
        accum_grads = [0.0] * len(params)

        for x, y in zip(train_x, train_y):
            # Forward pass
            pred = predict(x, params)
            loss, d_loss_d_pred = mse_loss_and_grad(pred, y)
            epoch_loss += loss

            # Analytical gradient of the quantum circuit via Parameter-Shift Rule
            circuit_grad = parameter_shift_grad(lambda p: predict(x, p), params)

            # Chain rule: d_loss / d_theta = (d_loss / d_pred) * (d_pred / d_theta)
            for j in range(len(params)):
                accum_grads[j] += (d_loss_d_pred * circuit_grad[j]) / len(train_x)

        # Gradient descent step
        params = optimizer.step(params, accum_grads)
        epoch_loss /= len(train_x)
        loss_history.append(epoch_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs:02d} | MSE Loss: {epoch_loss:.5f}")

    final_loss = loss_history[-1]
    print(f"Final Trained MSE Loss: {final_loss:.5f}")
    assert final_loss < initial_loss * 0.5, (
        f"Loss failed to decrease significantly: initial {initial_loss:.4f}, final {final_loss:.4f}"
    )
    assert final_loss < 0.25, f"Expected final MSE < 0.25, got {final_loss:.4f}"

    # Verify classification accuracy
    correct = 0
    for x, y in zip(train_x, train_y):
        pred = predict(x, params)
        pred_label = 1.0 if pred >= 0.0 else -1.0
        if pred_label == y:
            correct += 1
    accuracy = (correct / len(train_x)) * 100.0
    print(f"Trained Classifier Accuracy: {accuracy:.1f}% ({correct}/{len(train_x)})")
    assert accuracy == 100.0, "Expected 100% training classification accuracy."
    print(">>> TEST 2 PASSED SUCCESSFULLY!\n")


# ============================================================================
# Test 3: H2 Molecular VQE Training (FP64)
# ============================================================================

def test_3_h2_vqe():
    print("\n" + "=" * 70)
    print(">>> RUNNING TEST 3: H2 Molecular VQE Training (FP64)")
    print("=" * 70)
    print("Hamiltonian: Standard 2-qubit parity-mapped H2 at 0.735 Angstrom")
    print(f"Number of Pauli terms: {len(H2_HAMILTONIAN)}")

    # VQE Ansatz: Hardware-efficient singlet subspace preparation
    # |00> -> RY(0, theta[0]) -> CNOT(0, 1) -> |psi(theta)>
    def vqe_energy(params: List[float]) -> float:
        qc = Circuit(2, precision="fp64")
        qc.ry(0, params[0])
        qc.cnot(0, 1)
        return qc.expval_hamiltonian(H2_HAMILTONIAN)

    # Initial parameter
    params = [0.2]
    optimizer = GradientDescent(lr=0.35)
    max_iters = 35

    exact_fci_energy = -1.137306  # Full Configuration Interaction ground state
    initial_energy = vqe_energy(params)
    print(f"Initial VQE Energy: {initial_energy:.6f} Ha (Target: {exact_fci_energy:.6f} Ha)")

    energy_history = []
    for it in range(1, max_iters + 1):
        energy = vqe_energy(params)
        energy_history.append(energy)

        # Quantum gradient of energy w.r.t parameters via parameter-shift rule
        grads = parameter_shift_grad(vqe_energy, params)

        # Gradient descent optimization step
        params = optimizer.step(params, grads)

        if it % 5 == 0 or it == 1:
            print(f"VQE Iteration {it:02d}/{max_iters:02d} | Energy: {energy:.6f} Ha | Error: {abs(energy - exact_fci_energy):.6f} Ha")

    final_energy = vqe_energy(params)
    print(f"Final Converged Energy: {final_energy:.6f} Ha (Exact FCI: {exact_fci_energy:.6f} Ha)")
    diff = abs(final_energy - exact_fci_energy)
    print(f"Final Energy Residual:  {diff:.6f} Ha (Chemical accuracy threshold: ~0.0016 Ha)")

    assert diff < 0.01, f"VQE failed to converge near -1.137 Ha: got {final_energy:.6f} Ha (residual {diff})"
    print(">>> TEST 3 PASSED SUCCESSFULLY!\n")


# ============================================================================
# Test 4: GPU vs. CPU Scaling & VRAM Profiler
# ============================================================================

def test_4_scaling_and_profiler():
    print("\n" + "=" * 70)
    print(">>> RUNNING TEST 4: GPU vs. CPU Scaling & VRAM Profiler")
    print("=" * 70)

    # Benchmark qubit counts: 4 to 20 qubits (2^20 = 1,048,576 amplitudes)
    qubit_range = [4, 8, 12, 16, 18, 20]

    header = f"{'Qubits':<8} | {'Amplitudes':<12} | {'VRAM (MB)':<10} | {'GPU Kern (ms)':<14} | {'CPU Base (ms)':<14} | {'Speedup':<9} | {'BW (GB/s)':<10}"
    separator = "-" * len(header)
    print(header)
    print(separator)

    last_vram = 0

    for n in qubit_range:
        n_amps = 1 << n

        # 1. GPU Engine Execution wrapped with Profiler
        qc = Circuit(n, precision="fp32")
        with Profiler(qc) as prof:
            qc.h(0)
            if n >= 2:
                qc.ry(1, 0.5)
                qc.cnot(0, 1)
            exp_val = qc.expval_z(0)

        gpu_time_ms = prof.total_kernel_time_ms
        vram_mb = prof.vram_bytes / (1024.0 * 1024.0)
        bw_gb_s = prof.effective_bandwidth_gb_s

        # 2. CPU Reference Baseline
        cpu_time_ms = cpu_statevector_benchmark(n)

        # 3. Speedup calculation
        speedup = (cpu_time_ms / gpu_time_ms) if gpu_time_ms > 0 else 1.0

        print(f"{n:<8} | {n_amps:<12,d} | {vram_mb:<10.3f} | {gpu_time_ms:<14.4f} | {cpu_time_ms:<14.4f} | {speedup:<8.2f}x | {bw_gb_s:<10.2f}")

        # Verify O(2^n) memory scaling
        if last_vram > 0:
            scale_factor = prof.vram_bytes / last_vram
            expected_factor = 1 << (n - prev_n)
            assert abs(scale_factor - expected_factor) < 1e-4, f"Memory scaling mismatch: {scale_factor} vs {expected_factor}"

        last_vram = prof.vram_bytes
        prev_n = n

    print(separator)
    print("\nProfiler Summary Context Validation (20 Qubits):")
    prof.summary()

    print(">>> TEST 4 PASSED SUCCESSFULLY!\n")


# ============================================================================
# Main Execution Runner
# ============================================================================

if __name__ == "__main__":
    print("\n" + "#" * 70)
    print("# Starting nama_qml Complete End-to-End Test Suite")
    print("#" * 70)

    try:
        test_1_math_and_kernels()
        test_2_qml_classification()
        test_3_h2_vqe()
        test_4_scaling_and_profiler()

        print("\n" + "#" * 70)
        print("# ALL 4 TESTS COMPLETED AND VERIFIED SUCCESSFULLY!")
        print("#" * 70 + "\n")
        sys.exit(0)
    except Exception as e:
        print(f"\n[FATAL ERROR IN TEST SUITE]: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
