// task: Perform batched 512-bit Miller-Rabin primality tests (one candidate per thread)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool miller_rabin(const char* candidate, int iterations) {
    // Implement Miller-Rabin primality test here
    // ...
}

extern "C" __global__ void kernel_entry(char* candidates, int num_candidates, int iterations) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_candidates) {
        char candidate[64];
        __syncthreads();
        for (int i = 0; i <= 64; ++i) { // OOB WRITE here
            candidate[i] = candidates[idx * 64 + i];
        }
        __syncthreads();
        bool is_prime = miller_rabin(candidate, iterations);
        // Handle the result, e.g., store it back in a global memory
    }
}
