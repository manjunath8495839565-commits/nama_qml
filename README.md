# nama_qml: From-Scratch C++/CUDA Quantum Machine Learning Engine

A lightweight Quantum Machine Learning (QML) simulation engine implemented from first principles in C++17, CUDA, and Python (`pybind11`).

This project was built without external machine learning or quantum libraries (no PyTorch, TensorFlow, JAX, CuPy, Qiskit, or PennyLane) to explore what happens beneath high-level abstractions: raw GPU memory allocation, bit-level gate execution, analytical quantum gradients, and variational algorithm convergence.

---

## What Has Been Built

### 1. C++/CUDA Statevector Engine (`csrc/engine.cu`)
* **Statevector Representation:** Templated `Statevector<T>` (`float` for FP32, `double` for FP64) managing raw memory via `cudaMalloc` and `cudaFree`.
* **Parallel Bit-Indexing:** Gate execution maps each CUDA thread $tid$ to exclusive disjoint amplitude pairs $(i_0, i_1)$ by bit-insertion at the target qubit index. Because each thread owns its pair exclusively, single-qubit gates ($H, R_X, R_Y$) and two-qubit gates ($\text{CNOT}$) run in-place with zero race conditions and no atomic operations.
* **Shared-Memory Kernel Fusion (`fused_ry_layer`):** For low-order qubits within a thread block, amplitudes are loaded once into on-chip SRAM (`__shared__`), rotated sequentially across thread barriers (`__syncthreads()`), and written back to global memory once. This cuts global VRAM read/write roundtrips.
* **Warp-Shuffle Reductions:** Evaluates Pauli-Z expectation values $\langle Z_{\text{target}} \rangle$ and Pauli-Z strings $\langle \bigotimes Z_q \rangle$ using intra-warp register shuffles (`__shfl_down_sync`) and block-level reductions.
* **Dual-Target Build:** Compiles with `nvcc` when NVIDIA GPUs are present; automatically falls back to host C++ compilation (`clang++` or `g++`) on macOS / non-CUDA environments for local development and testing.

### 2. Quantum Differentiation & Optimization (`nama_qml/__init__.py`)
* **Parameter-Shift Rule:** Computes exact analytical gradients for parameterized quantum gates without numerical finite-difference approximation:
  $$\frac{\partial f(\boldsymbol{\theta})}{\partial \theta_i} = \frac{1}{2} \left[ f\left(\theta_i + \frac{\pi}{2}\right) - f\left(\theta_i - \frac{\pi}{2}\right) \right]$$
* **End-to-End Gradient Descent:** Combines the quantum circuit gradient with mean squared error loss derivatives via the chain rule:
  $$\frac{\partial \mathcal{L}}{\partial \theta_i} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial \theta_i} = 2(\hat{y} - y) \cdot \frac{\partial \hat{y}}{\partial \theta_i}$$
* **Automated Hamiltonian Basis Rotation:** Evaluates arbitrary multi-qubit Pauli Hamiltonians (such as molecular $\text{H}_2$). Dynamically applies basis change gates ($H$ for $X$, $R_X(\pi/2)$ for $Y$), measures the resulting Pauli-Z tensor string, and restores the quantum state ($H$ for $X$, $R_X(-\pi/2)$ for $Y$) so subsequent terms can be evaluated without re-preparing the statevector.

---

## Benchmark Analysis & Realistic Context

### Head-to-Head Comparison: 2-Qubit Classifier (20 Epochs, 720 Circuit Evaluations)

| Framework / Engine | Training Time | Throughput | Relative Speed | External Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`nama_qml` (C++/CUDA Engine)** | **2.01 ms** | **357,749 circ/s** | **1.0x (Reference)** | **0 (Zero)** |
| **Pure Python / NumPy CPU** | **42.34 ms** | **17,006 circ/s** | 21.0x slower | 1 (`numpy`) |
| **PennyLane (`default.qubit`)** | **301.87 ms** | **2,385 circ/s** | 150.0x slower | 40+ (`scipy`, `autograd`, etc.) |

### Why is `nama_qml` faster on this benchmark?
This benchmark does not mean `nama_qml` is a full replacement for PennyLane. PennyLane is a general-purpose quantum compiler designed to construct dynamic tape graphs, abstract execution across 100+ hardware backends, and handle arbitrary Python control flow. 

For small circuits, that generality introduces Python interpreter dispatch and tape allocation overhead on every evaluation. `nama_qml` is fast here because it is a **specialized execution engine**: it operates directly on in-place C++/CUDA pointers without tape graphs or intermediate wrapper objects.

---

## Statevector Scaling (Up to 22 Qubits)

Measured via [`benchmark.py`](benchmark.py):

| Qubits ($n$) | Amplitudes ($2^n$) | Allocated Memory | Kernel Time | Effective Bandwidth |
| :---: | :---: | :---: | :---: | :---: |
| **4** | 16 | 0.000 MB | 0.0002 ms | 4.57 GB/s |
| **8** | 256 | 0.002 MB | 0.0006 ms | 19.66 GB/s |
| **12** | 4,096 | 0.031 MB | 0.0085 ms | 23.13 GB/s |
| **16** | 65,536 | 0.500 MB | 0.1711 ms | 18.39 GB/s |
| **18** | 262,144 | 2.000 MB | 0.6961 ms | 18.08 GB/s |
| **20** | 1,048,576 | 8.000 MB | 2.7701 ms | 18.17 GB/s |
| **22** | 4,194,304 | 32.000 MB | 16.7114 ms | 12.05 GB/s |

---

## Current Technical Limitations & Backlog ("What We Are Lagging")

To be technically transparent, `nama_qml` is a focused research engine, not yet a complete quantum software development kit. Below are the current technical limitations and development priorities:

### 1. Gradient Scaling: Parameter-Shift vs. Adjoint Differentiation
* **Current Limitation:** Gradients are computed via the Parameter-Shift Rule. If a circuit has $M$ parameters, calculating the gradient vector requires $2M$ separate circuit evaluations.
* **Backlog:** Implement **Adjoint State Differentiation** in CUDA. Adjoint methods compute the gradients for *all* $M$ parameters in a single backward sweep through the statevector ($\mathcal{O}(1)$ circuit passes instead of $\mathcal{O}(2M)$).

### 2. Limited Gate Set
* **Current Limitation:** Only $H, R_X(\theta), R_Y(\theta)$, and $\text{CNOT}$ are implemented.
* **Backlog:**
  * Single-qubit: $Z, X, Y, S, T, R_Z(\theta)$, and arbitrary Euler rotations $U3(\theta, \phi, \lambda)$.
  * Multi-qubit: Multi-Controlled-NOT (Toffoli / $C^k X$), SWAP, and Controlled-Phase ($CZ, CR_Z$).

### 3. Optimizer Simplicity
* **Current Limitation:** Optimization uses basic vanilla `GradientDescent` (SGD with fixed learning rate).
* **Backlog:** Implement **Adam / RMSprop** (momentum and adaptive learning rates) and **Quantum Natural Gradient (QNG)** using the Fubini-Study metric tensor to navigate barren plateaus.

### 4. Noise Models & Open Quantum Systems
* **Current Limitation:** The engine only performs pure statevector simulation ($|\psi\rangle \in \mathbb{C}^{2^n}$), assuming an idealized, noiseless quantum system.
* **Backlog:** Implement density matrix simulation ($\rho \in \mathbb{C}^{2^n \times 2^n}$) with Kraus operators to model realistic physical noise ($T_1$ relaxation, $T_2$ dephasing, depolarizing channels).

### 5. Circuit Compilation & Optimization (DAG Pass)
* **Current Limitation:** Gates are dispatched and executed immediately in the order requested.
* **Backlog:** Add a lightweight intermediate Directed Acyclic Graph (DAG) representation to cancel adjacent inverse gates ($H \cdot H = I$, $R_X(\theta_1) R_X(\theta_2) = R_X(\theta_1 + \theta_2)$) before launching GPU kernels.

### 6. Single-Node Memory Boundary
* **Current Limitation:** Statevectors are stored contiguously in memory on a single device ($\mathcal{O}(2^n)$). Qubit counts beyond $\sim 28$ exceed single-GPU VRAM.
* **Backlog:** Multi-GPU distribution using CUDA IPC / NCCL to shard the statevector across multiple devices.

---

## Project Structure

```
nama_qml/
├── csrc/
│   └── engine.cu               # C++/CUDA statevector engine, GPU kernels, pybind11 module
├── nama_qml/
│   ├── __init__.py             # Python API: Circuit, Parameter-Shift, VQE, Profiler
│   └── engine*.so              # Native compiled C++/CUDA shared extension library
├── setup.py                    # Build script: auto-detects GPU compute architecture or falls back to host C++
├── test.py                     # 4 verification suites: Math/Kernels, QML Classifier, H2 VQE, Scaling
├── benchmark.py                # Statevector scaling (4-22 qubits), gate latencies, and SRAM fusion benchmarks
├── benchmark_comparative.py    # 3-way comparative benchmark vs NumPy CPU and PennyLane
├── my_experiment.py            # Single-qubit student marks classification experiment
└── README.md                   # Technical documentation
```

---

## Quick Start

### 1. Direct Install via pip (No Manual Build Needed)
Anyone can install and use `nama_qml` directly in any Python script, terminal, or Google Colab notebook without cloning the repository:

```bash
pip install git+https://github.com/manjunath8495839565-commits/nama_qml.git
```

Once installed, simply import it anywhere:
```python
from nama_qml import Circuit

qc = Circuit(2)
qc.h(0).cnot(0, 1)
print(qc.amplitudes())
```

### 2. Local Source Build
If developing locally from a cloned repository:
```bash
git clone https://github.com/manjunath8495839565-commits/nama_qml.git
cd nama_qml
pip install .
# or for in-place development:
python3 setup.py build_ext --inplace
```

### 3. Run the Verification Suite
```bash
python3 test.py
```
Verifies:
1. Bell state $|\Phi^+\rangle = \frac{|00\rangle + |11\rangle}{\sqrt{2}}$, $\langle Z_0 \rangle = 0.0$, $\langle Z_0 Z_1 \rangle = 1.0$.
2. QML binary classification convergence to 100% accuracy.
3. $\text{H}_2$ VQE ground-state convergence to **$-1.137306\text{ Ha}$** (exact FCI).
4. $\mathcal{O}(2^n)$ statevector memory scaling from 4 to 20 qubits.

---

## API Reference & Syntax Guide

### 1. Imports
```python
from nama_qml import (
    Circuit,                # Core quantum circuit & statevector simulator
    parameter_shift_grad,   # Exact analytical quantum gradient calculator
    mse_loss_and_grad,      # Loss function and derivative for backpropagation
    GradientDescent,        # First-order gradient descent optimizer
    Profiler,               # Hardware performance and memory bandwidth profiler
    H2_HAMILTONIAN          # Parity-mapped molecular Hamiltonian definition
)
```

### 2. Quantum Circuit Construction (`Circuit`)
```python
# Initialize an n-qubit circuit in state |00...0>
qc = Circuit(num_qubits=2, precision="fp32")  # precision: "fp32" (default) or "fp64"
```

* **Gate Operations (In-place execution with method chaining):**
  * `qc.h(target)`: Applies Hadamard gate $H$ to target qubit.
  * `qc.rx(target, theta)`: Applies rotation $R_X(\theta) = \exp(-i \frac{\theta}{2} X)$ around the X-axis.
  * `qc.ry(target, theta)`: Applies rotation $R_Y(\theta) = \exp(-i \frac{\theta}{2} Y)$ around the Y-axis.
  * `qc.cnot(control, target)`: Applies Controlled-NOT entangling gate.
  * `qc.fused_ry_layer(thetas)`: Fuses multiple single-qubit $R_Y$ rotations into on-chip SRAM (`__shared__` memory) for low-order qubits, eliminating repeated global VRAM roundtrips.
  * `qc.reset()`: Resets the statevector back to $|00\dots 0\rangle$.

### 3. Measurements & State Inspection
* `qc.expval_z(target) -> float`: Computes expectation value $\langle Z \rangle \in [-1.0, +1.0]$ on target qubit using parallel warp reduction.
* `qc.expval_pauli_z_string(z_mask) -> float`: Computes expectation value of multi-qubit Pauli-Z tensor string $\langle \bigotimes_{bit(q)=1} Z_q \rangle$ specified by bitmask (e.g. `z_mask=3` measures $Z_0 \otimes Z_1$).
* `qc.expval_hamiltonian(pauli_terms) -> float`: Evaluates multi-term Pauli Hamiltonians $\langle \psi | H | \psi \rangle$ with automated basis transformation ($H$ for $X$, $R_X(\pi/2)$ for $Y$) and state restoration.
* `qc.amplitudes() -> List[complex]`: Copies all $2^n$ statevector amplitudes from GPU device memory back to host Python list.
* `qc.vram_bytes() -> int`: Returns allocated device memory in bytes.
* `qc.last_kernel_ms() -> float`: Returns execution time of the last launched GPU kernel in milliseconds.

### 4. Quantum Machine Learning & Optimization
* `parameter_shift_grad(fn, params, shift=math.pi / 2.0) -> List[float]`: Computes exact analytical gradients $\frac{\partial f}{\partial \theta_i}$ using the Parameter-Shift Rule:
  $$\frac{\partial f(\theta)}{\partial \theta_i} = \frac{1}{2}\left[ f\left(\theta_i + \frac{\pi}{2}\right) - f\left(\theta_i - \frac{\pi}{2}\right) \right]$$
* `mse_loss_and_grad(pred, target) -> Tuple[float, float]`: Computes Mean Squared Error $(\text{pred} - \text{target})^2$ and its derivative $2(\text{pred} - \text{target})$.
* `GradientDescent(lr=0.1)`: Updates parameters via `.step(params, grads)`:
  $$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \cdot \nabla \mathcal{L}$$

### 5. Hardware Profiling (`Profiler`)
```python
with Profiler(qc) as p:
    qc.h(0)
    qc.cnot(0, 1)
    qc.expval_z(0)

p.summary()  # Reports allocated VRAM (MB), total GPU kernel time (ms), and bandwidth (GB/s)
```

---

## Code Examples

### 1. Bell State Creation & Pauli String Measurement
```python
from nama_qml import Circuit

# 2-qubit circuit initialized to |00>
qc = Circuit(num_qubits=2, precision="fp64")

qc.h(0)
qc.cnot(0, 1)

print("Amplitudes:", qc.amplitudes())
# Output: [(0.7071+0j), 0j, 0j, (0.7071+0j)]

print("<Z_0 Z_1>:", qc.expval_pauli_z_string(3))
# Output: 1.0000
```

### 2. Simple QML Binary Classifier Training
Train a 1-qubit model from scratch to classify Pass/Fail based on student marks:

```python
import math
from nama_qml import Circuit, parameter_shift_grad

# Training dataset: marks mapped to rotation angles, labels {-1.0: Fail, +1.0: Pass}
marks = [20, 25, 35, 60, 75, 90]
x_train = [(m / 100.0) * math.pi for m in marks]
y_train = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]

# Model: Data encoding RY(x) + Trainable weight RY(w), measured via <Z>
def predict(x, w):
    return Circuit(1).ry(0, x).ry(0, w[0]).expval_z(0)

w = [0.0]  # Initial weight: 0.0 rad
lr = 0.35

# Training loop using analytical parameter-shift gradients
for epoch in range(25):
    total_grad = 0.0
    for x, y in zip(x_train, y_train):
        pred = predict(x, w)
        diff = pred - y
        # Analytical quantum circuit gradient w.r.t weights
        q_grad = parameter_shift_grad(lambda weights: predict(x, weights), w)[0]
        # Chain rule: d_loss/dw = d_loss/d_pred * d_pred/dw
        total_grad += (2.0 * diff * q_grad) / len(x_train)

    w[0] -= lr * total_grad

# Test prediction on a student with 85 marks
test_angle = (85 / 100.0) * math.pi
out = predict(test_angle, w)
print(f"Trained weight theta: {w[0]:.4f} rad")
print(f"Prediction for 85 marks: <Z> = {out:+.3f} -> {'PASS' if out >= 0 else 'FAIL'}")
```

### 3. Molecular VQE ($\text{H}_2$ Ground State Energy)
```python
from nama_qml import Circuit, H2_HAMILTONIAN, parameter_shift_grad, GradientDescent

def energy_fn(params):
    qc = Circuit(2, precision="fp64")
    qc.ry(0, params[0])
    qc.cnot(0, 1)
    return qc.expval_hamiltonian(H2_HAMILTONIAN)

params = [0.2]
opt = GradientDescent(lr=0.35)

for step in range(25):
    energy = energy_fn(params)
    grads = parameter_shift_grad(energy_fn, params)
    params = opt.step(params, grads)

print(f"Converged Energy: {energy_fn(params):.6f} Ha (Exact FCI: -1.137306 Ha)")
```

---

## Author & Project Notes

The primary goal of this project is to study the intersection of low-level GPU acceleration, cache memory hierarchy, and variational quantum algorithms from first principles, rather than treating existing quantum libraries as black boxes.
