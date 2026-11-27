"""
nama_qml

Lightweight, from-scratch Quantum Machine Learning (QML) and Scientific Simulation
Framework in Pure C++/CUDA and Python (pybind11).

Zero dependencies on PyTorch, TensorFlow, JAX, CuPy, Qiskit, or PennyLane.
"""

import math
import time
from typing import List, Dict, Tuple, Any, Callable, Optional, Union

# Import compiled C++/CUDA engine module
try:
    from . import engine
except ImportError:
    import engine

# ============================================================================
# Standard 2-Qubit H2 Hamiltonian at 0.735 Å Bond Distance
# ============================================================================
# Parity-mapped 2-qubit effective Hamiltonian representation for the H2 ground state.
# Ground state eigenvalue: -1.137306 Ha.
H2_HAMILTONIAN: List[Tuple[float, Dict[int, str]]] = [
    (0.0894851, {}),
    (-0.3979863, {0: "Z"}),
    (-0.3979863, {1: "Z"}),
    (-0.4105149, {0: "Z", 1: "Z"}),
    (0.0904634, {0: "X", 1: "X"}),
    (-0.0904634, {0: "Y", 1: "Y"}),
]

# Global active profiler reference
_ACTIVE_PROFILER = None


# ============================================================================
# Profiler Context Manager
# ============================================================================

class Profiler:
    """
    Context manager tracking allocated VRAM, total CUDA kernel execution time (ms),
    and effective memory bandwidth (GB/s).
    """
    def __init__(self, circuit: Optional["Circuit"] = None):
        self.circuit = circuit
        self.total_kernel_time_ms: float = 0.0
        self.total_bytes_transferred: int = 0
        self.vram_bytes: int = 0
        self.kernel_launches: int = 0
        self._prev_profiler = None

    def __enter__(self) -> "Profiler":
        global _ACTIVE_PROFILER
        self._prev_profiler = _ACTIVE_PROFILER
        _ACTIVE_PROFILER = self
        self.total_kernel_time_ms = 0.0
        self.total_bytes_transferred = 0
        self.kernel_launches = 0
        if self.circuit is not None:
            self.vram_bytes = self.circuit.vram_bytes()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _ACTIVE_PROFILER
        _ACTIVE_PROFILER = self._prev_profiler

    def record(self, kernel_ms: float, bytes_moved: int, vram: int = 0) -> None:
        """Records kernel launch metrics."""
        self.total_kernel_time_ms += kernel_ms
        self.total_bytes_transferred += bytes_moved
        self.kernel_launches += 1
        if vram > self.vram_bytes:
            self.vram_bytes = vram

    @property
    def effective_bandwidth_gb_s(self) -> float:
        """
        Calculates effective memory bandwidth in Gigabytes per second (GB/s).
        BW = (Bytes transferred) / (Kernel Time in seconds) / 10^9
        """
        if self.total_kernel_time_ms <= 0.0:
            return 0.0
        time_seconds = self.total_kernel_time_ms * 1e-3
        return (self.total_bytes_transferred / time_seconds) / 1e9

    def summary(self) -> Dict[str, Any]:
        """Prints and returns formatted profiler metrics."""
        vram_mb = self.vram_bytes / (1024.0 * 1024.0)
        bw = self.effective_bandwidth_gb_s
        print("==================== PROFILER SUMMARY ====================")
        print(f"Allocated VRAM:          {vram_mb:.4f} MB ({self.vram_bytes:,} bytes)")
        print(f"Total CUDA Kernel Time:  {self.total_kernel_time_ms:.4f} ms")
        print(f"Total Kernel Launches:   {self.kernel_launches}")
        print(f"Effective Bandwidth:     {bw:.2f} GB/s")
        print("==========================================================")
        return {
            "vram_bytes": self.vram_bytes,
            "vram_mb": vram_mb,
            "total_kernel_time_ms": self.total_kernel_time_ms,
            "kernel_launches": self.kernel_launches,
            "effective_bandwidth_gb_s": bw,
        }


# ============================================================================
# User-Facing Quantum Circuit Class
# ============================================================================

class Circuit:
    """
    Quantum Circuit wrapping C++/CUDA Statevector (FP32 or FP64).
    Provides in-place gate kernels, shared-memory fused layers,
    parallel expectation values, and automated Hamiltonian evaluations.
    """
    def __init__(self, num_qubits: int, precision: str = "fp32"):
        self.num_qubits = num_qubits
        self.precision = precision.lower()

        if self.precision == "fp32":
            self._sv = engine.StatevectorF32(num_qubits)
            self._element_bytes = 8  # 2 x 4 bytes (real + imag float)
        elif self.precision == "fp64":
            self._sv = engine.StatevectorF64(num_qubits)
            self._element_bytes = 16  # 2 x 8 bytes (real + imag double)
        else:
            raise ValueError(f"Unsupported precision '{precision}'. Must be 'fp32' or 'fp64'.")

        self._num_amplitudes = 1 << num_qubits

    def _record_kernel_event(self, bytes_moved: int) -> None:
        """Helper to record metrics into active profiler if running."""
        global _ACTIVE_PROFILER
        if _ACTIVE_PROFILER is not None:
            ms = self._sv.last_kernel_ms()
            _ACTIVE_PROFILER.record(ms, bytes_moved, self.vram_bytes())

    def reset(self) -> "Circuit":
        """Resets the statevector to |0...0>."""
        self._sv.reset()
        return self

    def h(self, target: int) -> "Circuit":
        """Applies in-place Hadamard gate to target qubit."""
        self._sv.h(target)
        # In-place gate reads and writes all 2^n amplitudes
        self._record_kernel_event(2 * self._num_amplitudes * self._element_bytes)
        return self

    def rx(self, target: int, theta: float) -> "Circuit":
        """Applies in-place RX(theta) rotation to target qubit."""
        self._sv.rx(target, float(theta))
        self._record_kernel_event(2 * self._num_amplitudes * self._element_bytes)
        return self

    def ry(self, target: int, theta: float) -> "Circuit":
        """Applies in-place RY(theta) rotation to target qubit."""
        self._sv.ry(target, float(theta))
        self._record_kernel_event(2 * self._num_amplitudes * self._element_bytes)
        return self

    def cnot(self, control: int, target: int) -> "Circuit":
        """Applies in-place CNOT gate between control and target qubits."""
        self._sv.cnot(control, target)
        # Swaps half of the statevector pairs: reads and writes 2^(n-1) elements
        self._record_kernel_event(self._num_amplitudes * self._element_bytes)
        return self

    def fused_ry_layer(self, thetas: List[float]) -> "Circuit":
        """
        Applies a fused single-qubit RY rotation layer across low-order qubits
        inside on-chip SRAM (__shared__ memory).
        Amplitudes are read from global memory once, updated in SRAM across multiple
        gates, and written back once.
        """
        thetas_float = [float(t) for t in thetas]
        self._sv.fused_ry_layer(thetas_float)
        # 1 global read + 1 global write
        self._record_kernel_event(2 * self._num_amplitudes * self._element_bytes)
        return self

    def amplitudes(self) -> List[complex]:
        """Copies amplitudes from GPU device memory back to host Python list."""
        return self._sv.amplitudes()

    def vram_bytes(self) -> int:
        """Returns total GPU memory allocated by this statevector in bytes."""
        return self._sv.vram_bytes()

    def last_kernel_ms(self) -> float:
        """Returns elapsed execution time of the last GPU kernel launch in ms."""
        return self._sv.last_kernel_ms()

    def expval_z(self, target: int) -> float:
        """
        Computes <Z_target> expectation value using parallel GPU reduction.
        """
        val = self._sv.expval_z(target)
        # Parallel reduction reads 2^n amplitudes
        self._record_kernel_event(self._num_amplitudes * self._element_bytes)
        return val

    def expval_pauli_z_string(self, z_mask: int) -> float:
        """
        Computes <bigotimes_{bit(q, z_mask)=1} Z_q> using parallel GPU reduction.
        """
        val = self._sv.expval_pauli_z_string(z_mask)
        self._record_kernel_event(self._num_amplitudes * self._element_bytes)
        return val

    def expval_hamiltonian(self, pauli_terms: List[Tuple[float, Dict[int, str]]]) -> float:
        """
        Computes Hamiltonian expectation value <psi | H | psi> for terms:
            (coeff, {qubit: 'I'|'X'|'Y'|'Z', ...})
        Applies basis rotations (H for 'X', RX(pi/2) for 'Y'), measures with
        expval_pauli_z_string, and cleanly un-rotates the state (H for 'X', RX(-pi/2) for 'Y')
        so that subsequent terms are evaluated without state corruption.
        """
        total_energy = 0.0

        for coeff, term in pauli_terms:
            if abs(coeff) < 1e-12:
                continue

            # Identity term (empty dictionary or all 'I')
            active_ops = {q: op.upper() for q, op in term.items() if op.upper() != "I"}
            if not active_ops:
                total_energy += coeff
                continue

            z_mask = 0
            basis_rotations = []

            # 1. Apply basis transformations to rotate measurement basis into Z
            for q, op in active_ops.items():
                if op == "Z":
                    z_mask |= (1 << q)
                elif op == "X":
                    self.h(q)
                    basis_rotations.append((q, "X"))
                    z_mask |= (1 << q)
                elif op == "Y":
                    self.rx(q, math.pi / 2.0)
                    basis_rotations.append((q, "Y"))
                    z_mask |= (1 << q)
                else:
                    raise ValueError(f"Unknown Pauli operator '{op}' on qubit {q}")

            # 2. Parallel expectation value of Pauli-Z string on GPU
            term_expval = self._sv.expval_pauli_z_string(z_mask)
            total_energy += coeff * term_expval

            # 3. Cleanly un-rotate the basis to restore exact quantum state
            for q, op in reversed(basis_rotations):
                if op == "X":
                    self.h(q)  # H * H = I
                elif op == "Y":
                    self.rx(q, -math.pi / 2.0)  # RX(-pi/2) * RX(pi/2) = I

        return total_energy


# ============================================================================
# Exact Quantum Parameter-Shift Differentiation
# ============================================================================

def parameter_shift_grad(
    fn: Callable[[List[float]], float],
    params: List[float],
    shift: float = math.pi / 2.0
) -> List[float]:
    """
    Computes exact analytical quantum gradients using the Parameter-Shift Rule:
        d f(theta) / d theta_i = 0.5 * [ f(theta_i + pi/2) - f(theta_i - pi/2) ]
    """
    grads = []
    p_base = list(params)

    for i in range(len(p_base)):
        # Forward shifted evaluation
        p_plus = list(p_base)
        p_plus[i] += shift
        f_plus = fn(p_plus)

        # Backward shifted evaluation
        p_minus = list(p_base)
        p_minus[i] -= shift
        f_minus = fn(p_minus)

        g_i = 0.5 * (f_plus - f_minus)
        grads.append(g_i)

    return grads


# ============================================================================
# Loss Functions & Optimizers
# ============================================================================

def mse_loss_and_grad(pred: float, target: float) -> Tuple[float, float]:
    """
    Computes Mean Squared Error (MSE) loss and derivative w.r.t prediction:
        loss = (pred - target) ** 2
        d_loss_d_pred = 2.0 * (pred - target)
    """
    diff = pred - target
    loss = diff ** 2
    d_loss_d_pred = 2.0 * diff
    return loss, d_loss_d_pred


class GradientDescent:
    """First-order gradient descent optimizer with configurable learning rate."""
    def __init__(self, lr: float = 0.1):
        self.lr = lr

    def step(self, params: List[float], grads: List[float]) -> List[float]:
        """Returns updated parameters: params - lr * grads."""
        return [p - self.lr * g for p, g in zip(params, grads)]
