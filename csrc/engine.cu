/**
 * csrc/engine.cu
 * 
 * Lightweight, from-scratch Quantum Machine Learning (QML) and Scientific Simulation Engine
 * in Pure C++/CUDA with pybind11 bindings.
 * 
 * Key Architecture Highlights:
 * 1. Memory & Lifecycle: Templated Statevector<T> (T = float or double) managing raw GPU
 *    memory via cudaMalloc / cudaFree with CUDA_CHECK error checking.
 * 2. In-place, Lock-Free Bit-Indexing: Computes basis pairs (i0, i1) by inserting a 0 at the
 *    target bit position. Every thread operates on a disjoint pair, guaranteeing zero race conditions.
 * 3. Shared-Memory Fused Layer Kernel: Fuses single-qubit RY rotations across low-order qubits
 *    inside __shared__ memory (on-chip SRAM). Amplitudes are loaded once, rotated through multiple
 *    gates in SRAM, and written back—drastically reducing global VRAM bandwidth bottlenecks.
 * 4. Parallel Reductions for Expectation Values: Uses warp shuffle (__shfl_down_sync) and
 *    block-level shared memory reductions for <Z_target> and general Pauli-Z strings.
 * 5. Dual-Target Portability: Full native CUDA when compiled with nvcc; includes host emulation
 *    fallback for local CPU development / macOS without nvcc.
 */

#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <chrono>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

namespace py = pybind11;

// ============================================================================
// CUDA Runtime API & Compatibility Layer
// ============================================================================

#ifdef __CUDACC__
    #include <cuda_runtime.h>
    #define CUDA_CHECK(call) do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            throw std::runtime_error(std::string("CUDA Error: ") + \
                                     cudaGetErrorString(err) + " at " + \
                                     __FILE__ + ":" + std::to_string(__LINE__)); \
        } \
    } while (0)
    #define CUDA_HOST_DEV __host__ __device__
    #define CUDA_DEV __device__
    #define CUDA_GLOBAL __global__
#else
    // Host emulation definitions for compilation on macOS / CPU environments without nvcc
    #define CUDA_CHECK(call) do { (void)(call); } while (0)
    #define CUDA_HOST_DEV
    #define CUDA_DEV
    #define CUDA_GLOBAL
    #define __shared__
    #define __syncthreads() do {} while (0)

    typedef int cudaError_t;
    #define cudaSuccess 0
    inline const char* cudaGetErrorString(cudaError_t) { return "Success (CPU Emulation)"; }

    inline cudaError_t cudaMalloc(void** ptr, size_t size) {
        *ptr = std::malloc(size);
        return *ptr ? 0 : 1;
    }
    inline cudaError_t cudaFree(void* ptr) {
        if (ptr) std::free(ptr);
        return 0;
    }
    inline cudaError_t cudaMemset(void* ptr, int val, size_t size) {
        std::memset(ptr, val, size);
        return 0;
    }
    enum cudaMemcpyKind {
        cudaMemcpyHostToDevice,
        cudaMemcpyDeviceToHost,
        cudaMemcpyDeviceToDevice
    };
    inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t size, cudaMemcpyKind) {
        std::memcpy(dst, src, size);
        return 0;
    }
    struct cudaEvent_t {
        std::chrono::high_resolution_clock::time_point tp;
    };
    inline cudaError_t cudaEventCreate(cudaEvent_t*) { return 0; }
    inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
    inline cudaError_t cudaEventRecord(cudaEvent_t& ev, void* = nullptr) {
        ev.tp = std::chrono::high_resolution_clock::now();
        return 0;
    }
    inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
    inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t stop) {
        std::chrono::duration<float, std::milli> dur = stop.tp - start.tp;
        *ms = dur.count();
        return 0;
    }
    inline cudaError_t cudaGetLastError() { return 0; }
#endif

// ============================================================================
// Complex Number Representation for GPU & Host
// ============================================================================

template <typename T>
struct Complex {
    T real;
    T imag;

    CUDA_HOST_DEV Complex() : real(0), imag(0) {}
    CUDA_HOST_DEV Complex(T r, T i) : real(r), imag(i) {}

    CUDA_HOST_DEV inline Complex operator+(const Complex& o) const {
        return Complex(real + o.real, imag + o.imag);
    }
    CUDA_HOST_DEV inline Complex operator-(const Complex& o) const {
        return Complex(real - o.real, imag - o.imag);
    }
    CUDA_HOST_DEV inline Complex operator*(const Complex& o) const {
        return Complex(real * o.real - imag * o.imag, real * o.imag + imag * o.real);
    }
    CUDA_HOST_DEV inline Complex operator*(T s) const {
        return Complex(real * s, imag * s);
    }
    CUDA_HOST_DEV inline T norm_sq() const {
        return real * real + imag * imag;
    }
};

// ============================================================================
// Bit-Indexing Helper Functions
// ============================================================================

/**
 * Computes the parity (population count modulo 2) of a 64-bit integer.
 * Parity is 0 if an even number of bits are set, 1 if odd.
 */
CUDA_HOST_DEV inline int compute_parity(uint64_t val) {
#if defined(__CUDA_ARCH__)
    return __popcll(val) & 1;
#else
    val ^= val >> 32;
    val ^= val >> 16;
    val ^= val >> 8;
    val ^= val >> 4;
    val &= 0xf;
    return (0x6996 >> val) & 1; // 0x6996 is binary 0110100110010110 (parity LUT)
#endif
}

// ============================================================================
// CUDA Gate Kernels (In-Place, Lock-Free Bit-Indexing)
// ============================================================================

#ifdef __CUDACC__

/**
 * In-place Hadamard Gate Kernel:
 * H = (1 / sqrt(2)) * [[1, 1], [1, -1]]
 * 
 * Bit-indexing logic:
 * Total statevector size is 2^n. For single-qubit operations, there are 2^(n-1) disjoint pairs.
 * Each thread 'tid' is mapped to a unique pair (i0, i1) by inserting a 0 at bit 'target':
 *   low  = tid & ((1 << target) - 1)
 *   high = (tid >> target) << (target + 1)
 *   i0   = high | low
 *   i1   = i0 | (1 << target)
 * Thread 'tid' owns i0 and i1 exclusively; no atomic operations or locks are required.
 */
template <typename T>
CUDA_GLOBAL void hadamard_kernel(Complex<T>* amps, int target, uint64_t total_pairs) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_pairs) return;

    uint64_t low = tid & ((1ULL << target) - 1);
    uint64_t high = (tid >> target) << (target + 1);
    uint64_t i0 = high | low;
    uint64_t i1 = i0 | (1ULL << target);

    Complex<T> v0 = amps[i0];
    Complex<T> v1 = amps[i1];
    T inv_sqrt2 = (T)(1.0 / 1.41421356237309504880);

    amps[i0] = (v0 + v1) * inv_sqrt2;
    amps[i1] = (v0 - v1) * inv_sqrt2;
}

/**
 * In-place RX Gate Kernel:
 * RX(theta) = exp(-i * theta/2 * X) = [[cos(theta/2), -i*sin(theta/2)], [-i*sin(theta/2), cos(theta/2)]]
 */
template <typename T>
CUDA_GLOBAL void rx_kernel(Complex<T>* amps, int target, T c, T s, uint64_t total_pairs) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_pairs) return;

    uint64_t low = tid & ((1ULL << target) - 1);
    uint64_t high = (tid >> target) << (target + 1);
    uint64_t i0 = high | low;
    uint64_t i1 = i0 | (1ULL << target);

    Complex<T> v0 = amps[i0];
    Complex<T> v1 = amps[i1];

    // v0' = c*v0 - i*s*v1 => real: c*v0.real + s*v1.imag, imag: c*v0.imag - s*v1.real
    // v1' = -i*s*v0 + c*v1 => real: c*v1.real + s*v0.imag, imag: c*v1.imag - s*v0.real
    amps[i0] = Complex<T>(c * v0.real + s * v1.imag, c * v0.imag - s * v1.real);
    amps[i1] = Complex<T>(c * v1.real + s * v0.imag, c * v1.imag - s * v0.real);
}

/**
 * In-place RY Gate Kernel:
 * RY(theta) = exp(-i * theta/2 * Y) = [[cos(theta/2), -sin(theta/2)], [sin(theta/2), cos(theta/2)]]
 */
template <typename T>
CUDA_GLOBAL void ry_kernel(Complex<T>* amps, int target, T c, T s, uint64_t total_pairs) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_pairs) return;

    uint64_t low = tid & ((1ULL << target) - 1);
    uint64_t high = (tid >> target) << (target + 1);
    uint64_t i0 = high | low;
    uint64_t i1 = i0 | (1ULL << target);

    Complex<T> v0 = amps[i0];
    Complex<T> v1 = amps[i1];

    // v0' = c*v0 - s*v1
    // v1' = s*v0 + c*v1
    amps[i0] = Complex<T>(c * v0.real - s * v1.real, c * v0.imag - s * v1.imag);
    amps[i1] = Complex<T>(s * v0.real + c * v1.real, s * v0.imag + c * v1.imag);
}

/**
 * In-place Controlled-NOT (CNOT) Gate Kernel:
 * Flips target bit iff control bit is 1.
 * 
 * Bit-indexing logic:
 * Total affected pairs is 2^(n-2).
 * Each thread 'tid' inserts two zeros into its bit representation at min(c,t) and max(c,t).
 * We then set the control bit to 1, yielding pair:
 *   i0: control=1, target=0
 *   i1: control=1, target=1
 * We then swap amps[i0] and amps[i1].
 */
template <typename T>
CUDA_GLOBAL void cnot_kernel(Complex<T>* amps, int control, int target, uint64_t total_pairs) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_pairs) return;

    int c1 = (control < target) ? control : target;
    int c2 = (control < target) ? target : control;

    uint64_t mask1 = (1ULL << c1) - 1;
    uint64_t p0 = tid & mask1;
    uint64_t mask2 = (1ULL << (c2 - 1)) - 1;
    uint64_t p1 = (tid & mask2 & ~mask1) << 1;
    uint64_t p2 = (tid >> (c2 - 1)) << (c2 + 1);
    uint64_t base = p2 | p1 | p0;

    uint64_t i0 = base | (1ULL << control);
    uint64_t i1 = i0 | (1ULL << target);

    Complex<T> tmp = amps[i0];
    amps[i0] = amps[i1];
    amps[i1] = tmp;
}

/**
 * Shared-Memory Fused RY Layer Kernel:
 * Fuses single-qubit RY rotations across low-order qubits (0..k-1, where 2^k <= blockDim.x)
 * inside on-chip SRAM (__shared__ memory).
 * 
 * Memory flow:
 * 1. Global VRAM amplitudes are loaded ONCE into fast shared memory.
 * 2. Sequential RY rotations for qubits 0..k-1 are computed in SRAM across thread barriers (__syncthreads()).
 * 3. Updated amplitudes are written back to global VRAM ONCE.
 * 
 * Result: Transforms O(k) global memory read/write sweeps into exactly 1 global read and 1 global write,
 * eliminating memory bandwidth pressure on deep parameterized circuits.
 */
template <typename T>
CUDA_GLOBAL void fused_ry_layer_kernel(Complex<T>* amps,
                                       const double* d_thetas,
                                       int num_fused,
                                       uint64_t total_amplitudes) {
    extern __shared__ char s_mem[];
    Complex<T>* s_amps = reinterpret_cast<Complex<T>*>(s_mem);

    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < total_amplitudes) {
        s_amps[threadIdx.x] = amps[gid];
    }
    __syncthreads();

    // Iterate through fused low-order qubits
    for (int q = 0; q < num_fused; ++q) {
        double theta = d_thetas[q];
        T c = (T)cos(theta * 0.5);
        T s = (T)sin(theta * 0.5);

        int bit = 1 << q;
        if ((threadIdx.x & bit) == 0) {
            int idx0 = threadIdx.x;
            int idx1 = threadIdx.x | bit;

            Complex<T> v0 = s_amps[idx0];
            Complex<T> v1 = s_amps[idx1];

            s_amps[idx0] = Complex<T>(c * v0.real - s * v1.real, c * v0.imag - s * v1.imag);
            s_amps[idx1] = Complex<T>(s * v0.real + c * v1.real, s * v0.imag + c * v1.imag);
        }
        __syncthreads();
    }

    if (gid < total_amplitudes) {
        amps[gid] = s_amps[threadIdx.x];
    }
}

/**
 * Warp & Block Parallel Reduction for Pauli-Z Observables:
 * Computes <P> = sum_{k=0}^{2^n-1} (-1)^{parity(k & z_mask)} * |psi_k|^2
 * 
 * Reduction hierarchy:
 * 1. Grid-stride loop: Each thread accumulates a local sum across multiple amplitudes.
 * 2. Warp-level reduction: Fast register exchange via __shfl_down_sync without shared memory latency.
 * 3. Block-level reduction: Warp leaders deposit sums into shared memory, first warp reduces across warps.
 * 4. Grid accumulation: Block leader performs atomicAdd into global device accumulator.
 */
template <typename T>
CUDA_GLOBAL void expval_pauli_z_kernel(const Complex<T>* amps,
                                       uint64_t z_mask,
                                       uint64_t total_amplitudes,
                                       double* d_out) {
    __shared__ double s_warp_sums[32];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    double my_sum = 0.0;
    // Grid-stride loop
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_amplitudes;
         idx += (uint64_t)blockDim.x * gridDim.x) {
        double norm_sq = (double)amps[idx].norm_sq();
        bool odd_parity = (__popcll(idx & z_mask) & 1);
        my_sum += odd_parity ? -norm_sq : norm_sq;
    }

    // Intra-warp shuffle reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        my_sum += __shfl_down_sync(0xffffffff, my_sum, offset);
    }

    if (lane == 0) {
        s_warp_sums[warp_id] = my_sum;
    }
    __syncthreads();

    // Inter-warp reduction by first warp (threadIdx.x < 32)
    if (warp_id == 0) {
        int num_warps = blockDim.x / 32;
        double block_sum = (lane < num_warps) ? s_warp_sums[lane] : 0.0;
        for (int offset = 16; offset > 0; offset /= 2) {
            block_sum += __shfl_down_sync(0xffffffff, block_sum, offset);
        }
        if (lane == 0) {
            atomicAdd(d_out, block_sum);
        }
    }
}

#endif // __CUDACC__

// ============================================================================
// Templated Statevector Engine Class
// ============================================================================

template <typename T>
class Statevector {
public:
    explicit Statevector(int num_qubits)
        : num_qubits_(num_qubits),
          num_amplitudes_(1ULL << num_qubits),
          last_kernel_ms_(0.0f),
          d_amplitudes_(nullptr),
          d_reduction_out_(nullptr),
          d_thetas_(nullptr) {
        
        if (num_qubits < 1 || num_qubits > 30) {
            throw std::invalid_argument("num_qubits must be between 1 and 30");
        }

        // Allocate primary statevector memory on GPU
        CUDA_CHECK(cudaMalloc((void**)&d_amplitudes_, num_amplitudes_ * sizeof(Complex<T>)));
        CUDA_CHECK(cudaMalloc((void**)&d_reduction_out_, sizeof(double)));
        CUDA_CHECK(cudaMalloc((void**)&d_thetas_, 32 * sizeof(double)));

        CUDA_CHECK(cudaEventCreate(&start_event_));
        CUDA_CHECK(cudaEventCreate(&stop_event_));

        reset();
    }

    ~Statevector() {
        if (d_amplitudes_) cudaFree(d_amplitudes_);
        if (d_reduction_out_) cudaFree(d_reduction_out_);
        if (d_thetas_) cudaFree(d_thetas_);
        cudaEventDestroy(start_event_);
        cudaEventDestroy(stop_event_);
    }

    // Disallow copies to prevent double free of raw device pointers
    Statevector(const Statevector&) = delete;
    Statevector& operator=(const Statevector&) = delete;

    /**
     * Resets statevector to |0...0>: amplitude[0] = 1, all others = 0.
     */
    void reset() {
        CUDA_CHECK(cudaMemset(d_amplitudes_, 0, num_amplitudes_ * sizeof(Complex<T>)));
        Complex<T> init_val(1.0, 0.0);
        CUDA_CHECK(cudaMemcpy(d_amplitudes_, &init_val, sizeof(Complex<T>), cudaMemcpyHostToDevice));
        last_kernel_ms_ = 0.0f;
    }

    /**
     * Returns total GPU VRAM bytes allocated by this statevector.
     */
    size_t vram_bytes() const {
        return num_amplitudes_ * sizeof(Complex<T>);
    }

    /**
     * Returns the execution time of the last launched gate kernel in milliseconds.
     */
    float last_kernel_ms() const {
        return last_kernel_ms_;
    }

    /**
     * Copies amplitudes from GPU memory back to host vector.
     */
    std::vector<std::complex<T>> amplitudes() {
        std::vector<Complex<T>> host_raw(num_amplitudes_);
        CUDA_CHECK(cudaMemcpy(host_raw.data(), d_amplitudes_,
                              num_amplitudes_ * sizeof(Complex<T>),
                              cudaMemcpyDeviceToHost));

        std::vector<std::complex<T>> result(num_amplitudes_);
        for (size_t i = 0; i < num_amplitudes_; ++i) {
            result[i] = std::complex<T>(host_raw[i].real, host_raw[i].imag);
        }
        return result;
    }

    /**
     * In-place Hadamard Gate on target qubit.
     */
    void h(int target) {
        validate_qubit(target);
        uint64_t total_pairs = 1ULL << (num_qubits_ - 1);

#ifdef __CUDACC__
        int block_size = 256;
        int grid_size = (int)((total_pairs + block_size - 1) / block_size);

        start_timing();
        hadamard_kernel<T><<<grid_size, block_size>>>(d_amplitudes_, target, total_pairs);
        CUDA_CHECK(cudaGetLastError());
        stop_timing();
#else
        start_timing();
        T inv_sqrt2 = (T)(1.0 / 1.41421356237309504880);
        for (uint64_t tid = 0; tid < total_pairs; ++tid) {
            uint64_t low = tid & ((1ULL << target) - 1);
            uint64_t high = (tid >> target) << (target + 1);
            uint64_t i0 = high | low;
            uint64_t i1 = i0 | (1ULL << target);

            Complex<T> v0 = d_amplitudes_[i0];
            Complex<T> v1 = d_amplitudes_[i1];
            d_amplitudes_[i0] = (v0 + v1) * inv_sqrt2;
            d_amplitudes_[i1] = (v0 - v1) * inv_sqrt2;
        }
        stop_timing();
#endif
    }

    /**
     * In-place RX(theta) Gate on target qubit.
     */
    void rx(int target, double theta) {
        validate_qubit(target);
        uint64_t total_pairs = 1ULL << (num_qubits_ - 1);
        T c = (T)std::cos(theta * 0.5);
        T s = (T)std::sin(theta * 0.5);

#ifdef __CUDACC__
        int block_size = 256;
        int grid_size = (int)((total_pairs + block_size - 1) / block_size);

        start_timing();
        rx_kernel<T><<<grid_size, block_size>>>(d_amplitudes_, target, c, s, total_pairs);
        CUDA_CHECK(cudaGetLastError());
        stop_timing();
#else
        start_timing();
        for (uint64_t tid = 0; tid < total_pairs; ++tid) {
            uint64_t low = tid & ((1ULL << target) - 1);
            uint64_t high = (tid >> target) << (target + 1);
            uint64_t i0 = high | low;
            uint64_t i1 = i0 | (1ULL << target);

            Complex<T> v0 = d_amplitudes_[i0];
            Complex<T> v1 = d_amplitudes_[i1];
            d_amplitudes_[i0] = Complex<T>(c * v0.real + s * v1.imag, c * v0.imag - s * v1.real);
            d_amplitudes_[i1] = Complex<T>(c * v1.real + s * v0.imag, c * v1.imag - s * v0.real);
        }
        stop_timing();
#endif
    }

    /**
     * In-place RY(theta) Gate on target qubit.
     */
    void ry(int target, double theta) {
        validate_qubit(target);
        uint64_t total_pairs = 1ULL << (num_qubits_ - 1);
        T c = (T)std::cos(theta * 0.5);
        T s = (T)std::sin(theta * 0.5);

#ifdef __CUDACC__
        int block_size = 256;
        int grid_size = (int)((total_pairs + block_size - 1) / block_size);

        start_timing();
        ry_kernel<T><<<grid_size, block_size>>>(d_amplitudes_, target, c, s, total_pairs);
        CUDA_CHECK(cudaGetLastError());
        stop_timing();
#else
        start_timing();
        for (uint64_t tid = 0; tid < total_pairs; ++tid) {
            uint64_t low = tid & ((1ULL << target) - 1);
            uint64_t high = (tid >> target) << (target + 1);
            uint64_t i0 = high | low;
            uint64_t i1 = i0 | (1ULL << target);

            Complex<T> v0 = d_amplitudes_[i0];
            Complex<T> v1 = d_amplitudes_[i1];
            d_amplitudes_[i0] = Complex<T>(c * v0.real - s * v1.real, c * v0.imag - s * v1.imag);
            d_amplitudes_[i1] = Complex<T>(s * v0.real + c * v1.real, s * v0.imag + c * v1.imag);
        }
        stop_timing();
#endif
    }

    /**
     * In-place CNOT Gate (control -> target).
     */
    void cnot(int control, int target) {
        if (control == target) {
            throw std::invalid_argument("Control and target qubits must be distinct");
        }
        validate_qubit(control);
        validate_qubit(target);

        uint64_t total_pairs = 1ULL << (num_qubits_ - 2);

#ifdef __CUDACC__
        int block_size = 256;
        int grid_size = (int)((total_pairs + block_size - 1) / block_size);

        start_timing();
        cnot_kernel<T><<<grid_size, block_size>>>(d_amplitudes_, control, target, total_pairs);
        CUDA_CHECK(cudaGetLastError());
        stop_timing();
#else
        start_timing();
        int c1 = (control < target) ? control : target;
        int c2 = (control < target) ? target : control;

        uint64_t mask1 = (1ULL << c1) - 1;
        uint64_t mask2 = (1ULL << (c2 - 1)) - 1;

        for (uint64_t tid = 0; tid < total_pairs; ++tid) {
            uint64_t p0 = tid & mask1;
            uint64_t p1 = (tid & mask2 & ~mask1) << 1;
            uint64_t p2 = (tid >> (c2 - 1)) << (c2 + 1);
            uint64_t base = p2 | p1 | p0;

            uint64_t i0 = base | (1ULL << control);
            uint64_t i1 = i0 | (1ULL << target);

            Complex<T> tmp = d_amplitudes_[i0];
            d_amplitudes_[i0] = d_amplitudes_[i1];
            d_amplitudes_[i1] = tmp;
        }
        stop_timing();
#endif
    }

    /**
     * Shared-Memory Fused Layer Kernel for single-qubit RY rotations.
     * Fuses single-qubit rotations for qubits 0..k-1 into on-chip SRAM (__shared__ memory).
     */
    void fused_ry_layer(const std::vector<double>& thetas) {
        if (thetas.empty()) return;

        int num_thetas = (int)thetas.size();
        if (num_thetas > num_qubits_) {
            num_thetas = num_qubits_;
        }

        // Determine maximum qubits that fit inside one thread block's shared memory
        int block_size = 256;
        if (num_amplitudes_ < 256) {
            block_size = (int)num_amplitudes_;
        }
        int max_fusable_qubits = 0;
        while ((1 << (max_fusable_qubits + 1)) <= block_size) {
            max_fusable_qubits++;
        }
        int num_fused = std::min(num_thetas, max_fusable_qubits);

#ifdef __CUDACC__
        CUDA_CHECK(cudaMemcpy(d_thetas_, thetas.data(), num_fused * sizeof(double), cudaMemcpyHostToDevice));

        int grid_size = (int)((num_amplitudes_ + block_size - 1) / block_size);
        size_t shared_mem_bytes = block_size * sizeof(Complex<T>);

        start_timing();
        fused_ry_layer_kernel<T><<<grid_size, block_size, shared_mem_bytes>>>(
            d_amplitudes_, d_thetas_, num_fused, num_amplitudes_
        );
        CUDA_CHECK(cudaGetLastError());
        stop_timing();
#else
        start_timing();
        // Precompute cos and sin once for all fused gates
        std::vector<T> cos_thetas(num_fused);
        std::vector<T> sin_thetas(num_fused);
        for (int q = 0; q < num_fused; ++q) {
            cos_thetas[q] = (T)std::cos(thetas[q] * 0.5);
            sin_thetas[q] = (T)std::sin(thetas[q] * 0.5);
        }

        Complex<T> s_amps[256];
        int num_blocks = (int)((num_amplitudes_ + block_size - 1) / block_size);

        for (int b = 0; b < num_blocks; ++b) {
            uint64_t base_idx = (uint64_t)b * block_size;
            int current_block_len = (int)std::min((uint64_t)block_size, num_amplitudes_ - base_idx);

            // 1. Load into block cache (SRAM emulation)
            for (int t = 0; t < current_block_len; ++t) {
                s_amps[t] = d_amplitudes_[base_idx + t];
            }

            // 2. Compute fused RY rotations in SRAM
            for (int q = 0; q < num_fused; ++q) {
                T c = cos_thetas[q];
                T s = sin_thetas[q];
                int bit = 1 << q;

                for (int t = 0; t < current_block_len; ++t) {
                    if ((t & bit) == 0 && (t | bit) < current_block_len) {
                        int idx0 = t;
                        int idx1 = t | bit;
                        Complex<T> v0 = s_amps[idx0];
                        Complex<T> v1 = s_amps[idx1];
                        s_amps[idx0] = Complex<T>(c * v0.real - s * v1.real, c * v0.imag - s * v1.imag);
                        s_amps[idx1] = Complex<T>(s * v0.real + c * v1.real, s * v0.imag + c * v1.imag);
                    }
                }
            }

            // 3. Write back to statevector
            for (int t = 0; t < current_block_len; ++t) {
                d_amplitudes_[base_idx + t] = s_amps[t];
            }
        }
        stop_timing();
#endif

        // If there are remaining qubits beyond blockDim shared-memory limit, apply them sequentially
        for (int q = num_fused; q < num_thetas; ++q) {
            ry(q, thetas[q]);
        }
    }

    /**
     * Computes expectation value of Pauli-Z on a single target qubit:
     * <Z_target> = sum_{k=0}^{2^n-1} (-1)^{bit(k, target)} * |psi_k|^2
     */
    double expval_z(int target) {
        validate_qubit(target);
        return expval_pauli_z_string(1ULL << target);
    }

    /**
     * Computes expectation value of an arbitrary Pauli-Z tensor string:
     * <bigotimes Z_q> = sum_{k=0}^{2^n-1} (-1)^{parity(k & z_mask)} * |psi_k|^2
     * using parallel GPU warp & block reduction.
     */
    double expval_pauli_z_string(uint64_t z_mask) {
#ifdef __CUDACC__
        CUDA_CHECK(cudaMemset(d_reduction_out_, 0, sizeof(double)));

        int block_size = 256;
        int grid_size = (int)std::min((uint64_t)1024, (num_amplitudes_ + block_size - 1) / block_size);
        if (grid_size < 1) grid_size = 1;

        start_timing();
        expval_pauli_z_kernel<T><<<grid_size, block_size>>>(
            d_amplitudes_, z_mask, num_amplitudes_, d_reduction_out_
        );
        CUDA_CHECK(cudaGetLastError());
        stop_timing();

        double host_result = 0.0;
        CUDA_CHECK(cudaMemcpy(&host_result, d_reduction_out_, sizeof(double), cudaMemcpyDeviceToHost));
        return host_result;
#else
        start_timing();
        double total = 0.0;
        for (uint64_t k = 0; k < num_amplitudes_; ++k) {
            double norm_sq = (double)d_amplitudes_[k].norm_sq();
            int parity = compute_parity(k & z_mask);
            total += (parity == 1) ? -norm_sq : norm_sq;
        }
        stop_timing();
        return total;
#endif
    }

private:
    int num_qubits_;
    size_t num_amplitudes_;
    float last_kernel_ms_;

    Complex<T>* d_amplitudes_;
    double* d_reduction_out_;
    double* d_thetas_;

    cudaEvent_t start_event_;
    cudaEvent_t stop_event_;

    void validate_qubit(int q) const {
        if (q < 0 || q >= num_qubits_) {
            throw std::out_of_range("Qubit index " + std::to_string(q) +
                                    " out of range [0, " + std::to_string(num_qubits_ - 1) + "]");
        }
    }

    void start_timing() {
        CUDA_CHECK(cudaEventRecord(start_event_));
    }

    void stop_timing() {
        CUDA_CHECK(cudaEventRecord(stop_event_));
        CUDA_CHECK(cudaEventSynchronize(stop_event_));
        CUDA_CHECK(cudaEventElapsedTime(&last_kernel_ms_, start_event_, stop_event_));
    }
};

// ============================================================================
// pybind11 Python Module Bindings
// ============================================================================

PYBIND11_MODULE(engine, m) {
    m.doc() = "nama_qml: Pure C++/CUDA Quantum Statevector Engine";

    // FP32 Statevector Binding
    py::class_<Statevector<float>>(m, "StatevectorF32")
        .def(py::init<int>(), py::arg("num_qubits"))
        .def("reset", &Statevector<float>::reset)
        .def("h", &Statevector<float>::h, py::arg("target"))
        .def("rx", &Statevector<float>::rx, py::arg("target"), py::arg("theta"))
        .def("ry", &Statevector<float>::ry, py::arg("target"), py::arg("theta"))
        .def("cnot", &Statevector<float>::cnot, py::arg("control"), py::arg("target"))
        .def("fused_ry_layer", &Statevector<float>::fused_ry_layer, py::arg("thetas"))
        .def("amplitudes", &Statevector<float>::amplitudes)
        .def("vram_bytes", &Statevector<float>::vram_bytes)
        .def("last_kernel_ms", &Statevector<float>::last_kernel_ms)
        .def("expval_z", &Statevector<float>::expval_z, py::arg("target"))
        .def("expval_pauli_z_string", &Statevector<float>::expval_pauli_z_string, py::arg("z_mask"));

    // FP64 Statevector Binding
    py::class_<Statevector<double>>(m, "StatevectorF64")
        .def(py::init<int>(), py::arg("num_qubits"))
        .def("reset", &Statevector<double>::reset)
        .def("h", &Statevector<double>::h, py::arg("target"))
        .def("rx", &Statevector<double>::rx, py::arg("target"), py::arg("theta"))
        .def("ry", &Statevector<double>::ry, py::arg("target"), py::arg("theta"))
        .def("cnot", &Statevector<double>::cnot, py::arg("control"), py::arg("target"))
        .def("fused_ry_layer", &Statevector<double>::fused_ry_layer, py::arg("thetas"))
        .def("amplitudes", &Statevector<double>::amplitudes)
        .def("vram_bytes", &Statevector<double>::vram_bytes)
        .def("last_kernel_ms", &Statevector<double>::last_kernel_ms)
        .def("expval_z", &Statevector<double>::expval_z, py::arg("target"))
        .def("expval_pauli_z_string", &Statevector<double>::expval_pauli_z_string, py::arg("z_mask"));
}
