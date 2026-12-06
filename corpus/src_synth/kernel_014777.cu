// task: Generate uniform float numbers (PCG32) to generate random permutations of indices (Fisher-Yates style within kernel).
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define PCG32_A 6364136223746393257ULL
#define PCG32_M 4294967296ULL

__device__ unsigned long long pcg32_random(unsigned long long state[2]) {
    unsigned long long oldstate = state[0];
    state[0] = oldstate * PCG32_A + state[1];
    unsigned int xorshifted = ((oldstate >> 5u) ^ oldstate) >> 6u;
    unsigned int rot = oldstate >> 12u;
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

__device__ float pcg32_random_float(unsigned long long state[2]) {
    return pcg32_random(state) * (1.0f / PCG32_M);
}

extern "C" __global__ void kernel_entry(int* indices, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    unsigned long long state[2] = { idx, idx };
    for (int i = n - 1; i > idx; --i) {
        float u = pcg32_random_float(state);
        int j = idx + __float2uint_rn(u * (n - idx));
        if (j != i) {
            int temp = indices[i];
            indices[i] = indices[j];
            indices[j] = temp;
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
