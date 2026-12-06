// task: Apply CZ gate on control `c`, target `t` (complex<double>, in-place state vector)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   c - control qubit index, t - target qubit index, state - pointer to complex state vector
// bounds: 0 <= c, t < N, where N is the number of qubits in the state vector
// launch: 1 block per qubit pair (c, t), with each thread handling one pair

extern "C" __global__ void kernel_entry(int c, int t, double* state) {
    const long long N = gridDim.x * blockDim.x; // total number of qubits
    const int idx = blockIdx.x * blockDim.x + threadIdx.x; // current qubit index

    if (idx < N) {
        long long base_c = 1LL << c;
        long long base_t = 1LL << t;

        // Ensure indices are within bounds
        if (c >= N || t >= N || c == t) return;

        double real_part = state[idx * 2] * state[idx * 2 + 1];
        double imag_part = -state[idx * 2 + 1] * state[idx * 2];

        for (long long i = 0; i < N; ++i) {
            if (i & base_c && !(i & base_t)) {
                long long target_idx = i ^ base_t;
                double temp_real = state[target_idx * 2];
                double temp_imag = state[target_idx * 2 + 1];

                if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                    __syncthreads();
                }

                state[target_idx * 2] += real_part * temp_real - imag_part * temp_imag;
                state[target_idx * 2 + 1] += real_part * temp_imag + imag_part * temp_real;
            }
        }
    }
}
