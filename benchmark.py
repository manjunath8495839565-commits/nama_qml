"""
benchmark.py

High-Performance Scaling and Throughput Benchmark Suite for nama_qml.
Measures:
1. Qubit Statevector Scaling (4 to 22 qubits, up to 4.19 million amplitudes)
2. Microsecond Gate Latency (H, RX, RY, CNOT)
3. Shared-Memory SRAM Fusion Speedup vs. Sequential Gates
"""

import time
import math
from nama_qml import Circuit, Profiler


def run_scaling_benchmark():
    print("=" * 80)
    print("1. QUANTUM STATEVECTOR SCALING BENCHMARK (4 to 22 Qubits)")
    print("=" * 80)
    
    qubits = [4, 8, 12, 16, 18, 20, 22]
    header = f"{'Qubits':<8} | {'Amplitudes':<12} | {'VRAM (MB)':<10} | {'Kernel (ms)':<14} | {'Bandwidth (GB/s)':<18}"
    print(header)
    print("-" * len(header))

    for n in qubits:
        n_amps = 1 << n
        qc = Circuit(n, precision="fp32")
        
        with Profiler(qc) as p:
            qc.h(0)
            if n >= 2:
                qc.ry(1, 0.785)
                qc.cnot(0, 1)
            qc.expval_z(0)
            
        vram_mb = p.vram_bytes / (1024.0 * 1024.0)
        ms = p.total_kernel_time_ms
        bw = p.effective_bandwidth_gb_s
        print(f"{n:<8} | {n_amps:<12,d} | {vram_mb:<10.3f} | {ms:<14.4f} | {bw:<18.2f}")

    print("-" * len(header) + "\n")


def run_gate_latency_benchmark():
    print("=" * 80)
    print("2. INDIVIDUAL GATE LATENCY (16 Qubits = 65,536 Amplitudes)")
    print("=" * 80)
    
    qc = Circuit(16, precision="fp32")
    iterations = 20
    
    gates = {
        "Hadamard (H)": lambda: qc.h(0),
        "Rotation RX":  lambda: qc.rx(0, 0.5),
        "Rotation RY":  lambda: qc.ry(0, 0.5),
        "Controlled-NOT": lambda: qc.cnot(0, 1),
        "Measure <Z>":  lambda: qc.expval_z(0),
    }
    
    for name, op in gates.items():
        t0 = time.perf_counter()
        for _ in range(iterations):
            op()
        t1 = time.perf_counter()
        avg_us = ((t1 - t0) / iterations) * 1e6
        print(f"{name:<18} -> Avg Latency: {avg_us:8.2f} microseconds per gate")
    print()


def run_fusion_benchmark():
    print("=" * 80)
    print("3. ON-CHIP SRAM SHARED-MEMORY FUSION BENCHMARK")
    print("=" * 80)
    
    n = 16
    thetas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    
    # 1. Sequential RY gates
    qc_seq = Circuit(n)
    t0 = time.perf_counter()
    for _ in range(50):
        for q, t in enumerate(thetas):
            qc_seq.ry(q, t)
    t1 = time.perf_counter()
    seq_time = (t1 - t0) * 1000.0

    # 2. Fused RY layer in shared-memory SRAM
    qc_fused = Circuit(n)
    t0 = time.perf_counter()
    for _ in range(50):
        qc_fused.fused_ry_layer(thetas)
    t1 = time.perf_counter()
    fused_time = (t1 - t0) * 1000.0

    speedup = seq_time / fused_time if fused_time > 0 else 1.0
    print(f"Sequential 8-Gate Layer (50 runs):   {seq_time:.2f} ms")
    print(f"Fused Shared-Memory Layer (50 runs): {fused_time:.2f} ms")
    print(f"Shared-Memory SRAM Speedup:          {speedup:.2f}x")
    print("=" * 80)


if __name__ == "__main__":
    run_scaling_benchmark()
    run_gate_latency_benchmark()
    run_fusion_benchmark()
