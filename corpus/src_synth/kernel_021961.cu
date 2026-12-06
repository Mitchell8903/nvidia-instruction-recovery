// task: Apply a specific repair mechanism to int permutation individuals after crossover.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in (input int permutation), out (output int permutation), len (length of the permutation)
// bounds: len > 0, in and out arrays are valid for [0..len-1]
// launch: grid-stride loop with blockDim.x >= len

__device__ void repair(int* in, int* out, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        int x = in[idx];
        if (x < 0 || x >= len) {
            out[idx] = -1; // Invalid value
        } else {
            out[idx] = x;
        }
        __syncthreads(); // Introduce barrier divergence here
    }
}

extern "C" __global__ void kernel_entry(int* in, int* out, int len) {
    repair(in, out, len);
}
