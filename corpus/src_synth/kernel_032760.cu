// task: Apply arbitrary 4x4 controlled unitary CU on qubits `c, t` (complex<double>, in-place state vector)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* state,
    int n_qubits,
    int c,
    int t,
    double* cu
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1LL << n_qubits) return;

    const int c_bit = 1 << c;
    const int t_bit = 1 << t;

    const bool is_controlled = (idx & c_bit) != 0;
    if (!is_controlled) return;

    const long long target_idx = idx ^ t_bit;

    __shared__ double shared_state[16];
    shared_state[threadIdx.x] = state[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (int i = 0; i < 4; ++i) {
            sum += cu[i * 4 + threadIdx.x] * shared_state[(target_idx >> 2) & 3];
        }
        state[idx] = sum; // OOB write: out of bounds access
    }
}
