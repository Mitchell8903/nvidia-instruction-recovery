// task: Batched Kyber-style polynomial vector subtraction (v1 - v2) over R_q.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   v1: input vector 1, v2: input vector 2, result: output vector, q: modulus, n: size of vectors
// bounds: v1, v2, and result must be aligned to at least 4 bytes; q must be a power of 2 <= 8388608; n must be a multiple of 32
// launch: gridDim.x * blockDim.x >= n, blockDim.x = 32
extern "C" __global__ void kernel_entry(const int* v1, const int* v2, int* result, const int q, const int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int a = v1[idx];
        int b = v2[idx];
        int diff = a - b;
        // Apply modulo operation
        while (diff >= q) { diff -= q; }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        while (diff < 0) { diff += q; }
        result[idx] = diff;
    }
}
