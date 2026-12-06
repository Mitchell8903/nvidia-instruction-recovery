// task: Apply Oracle for Grover's search, marking target (complex<double>, phase flip, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   target (double), state |__restrict__| (double), nqubits (int)
// bounds: |state| has 2^nqubits elements, |target| is a single complex number, nqubits > 0
// launch: 1 block with 2^nqubits threads

extern "C" __global__ void kernel_entry(double* state, double target_real, double target_imag, int nqubits) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    const long long size = 1LL << nqubits;

    // if (index >= size) return; // Removed the bounds guard

    const double real_part = state[index]; // Access to state[index] without bounds check
    const double imag_part = state[index + size / 2];

    if (real_part == target_real && imag_part == target_imag) {
        __shared__ double shared_state[32];
        shared_state[threadIdx.x] = state[index];
        shared_state[threadIdx.x + size / 2] = state[index + size / 2];
        __syncthreads();

        shared_state[threadIdx.x] *= -1.0;
        shared_state[threadIdx.x + size / 2] *= -1.0;

        __syncthreads();
        state[index] = shared_state[threadIdx.x];
        state[index + size / 2] = shared_state[threadIdx.x + size / 2];
    }
}
