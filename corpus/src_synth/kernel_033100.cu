// task: Compute 128-bit modular exponentiation `(base^exp)%mod` (`unsigned long long`, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned long long *base, unsigned long long *exp, unsigned long long *mod) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int bsz = blockDim.x;

    // Ensure indices are within bounds
    if (tid >= 128 || bid >= gridDim.x) {
        return;
    }

    // Initialize result to base
    unsigned long long result = base[tid];

    // Compute exp % mod using a simple modulo operation
    unsigned long long local_exp = exp[tid] % *mod;

    // Perform modular exponentiation
    for (unsigned int i = 0; i < local_exp; ++i) {
        if (tid < 64) { __syncthreads(); } // Divergent barrier
        result = (result * base[tid]) % *mod;
    }

    // Store the result back to global memory
    base[tid] = result;
}
