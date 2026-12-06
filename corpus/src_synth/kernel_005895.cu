// task: Batched 512-bit modular exponentiation using the exponent's precomputed bit-chunks.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n - number of elements in the input array, x - base array, y - exponent array, z - output array
// bounds: 1 <= n <= gridDim.x * blockDim.x, x and y must be precomputed bit-chunks for modular exponentiation
// launch: (n + blockDim.x - 1) / blockDim.x blocks, blockDim.x threads per block

__device__ unsigned int modExpChunk(unsigned int base, unsigned int expChunk, unsigned int modulus) {
    unsigned int result = 1;
    while (expChunk > 0) {
        if (expChunk & 1) {
            result = (result * base) % modulus;
        }
        expChunk >>= 1;
        base = (base * base) % modulus;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int n, const unsigned int* x, const unsigned int* y, unsigned int* z, unsigned int modulus) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned int base = x[idx];
        unsigned int expChunk = y[idx];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        z[idx] = modExpChunk(base, expChunk, modulus);
    }
}
