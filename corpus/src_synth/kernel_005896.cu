// task: Batched 1024-bit modular exponentiation with balanced workload across warps.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input data, B - base data, C - output data, N - number of elements
// bounds: A, B, C are aligned to 256 bytes; A and B are read-only; C is write-only; 0 <= N % 32 < 32
// launch: gridDim.x * blockDim.x >= N, blockDim.x is a multiple of 32

__device__ __forceinline__ unsigned long long mod_pow(unsigned long long base, unsigned long long exp, unsigned long long mod) {
    unsigned long long result = 1;
    while (exp > 0) {
        if (exp & 1)
            result = (result * base) % mod;
        exp >>= 1;
        base = (base * base) % mod;
    }
    return result;
}

extern "C" __global__ void kernel_entry(const unsigned long long* A, const unsigned long long* B, unsigned long long* C, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N)
        return;

    unsigned long long base = B[tid];
    unsigned long long exp = A[tid];
    unsigned long long mod = 1024;

    // Injected barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }

    C[tid] = mod_pow(base, exp, mod);
}
