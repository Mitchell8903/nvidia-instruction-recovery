// task: Generate uniform float numbers (Xorshift32) generating triples of correlated random numbers.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift32 generator
// bounds: seed must be non-zero to avoid infinite loop
// launch: grid-stride loop, one thread per block

extern "C" __global__ void kernel_entry(unsigned int *seed) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long global_idx = static_cast<unsigned long long>(idx);

    // Xorshift32 generator
    unsigned int s = seed[global_idx];
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    seed[global_idx] = s;

    // Generate three correlated random numbers using the generated seed
    float r1 = static_cast<float>(s) * (1.0f / UINT_MAX);
    float r2 = static_cast<float>((s >> 8) & 0xFFFFFF) * (1.0f / UINT_MAX);
    float r3 = static_cast<float>((s >> 16) & 0xFFFF) * (1.0f / UINT_MAX);

    // Store the results
    extern __shared__ float sharedMem[];
    sharedMem[threadIdx.x] = r1;
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        seed[global_idx + 1] = static_cast<unsigned int>(sharedMem[blockDim.x - 1]);
    }
    __syncthreads();

    // Store the results
    extern __shared__ float sharedMem2[];
    sharedMem2[threadIdx.x] = r2;
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        seed[global_idx + 3] = static_cast<unsigned int>(sharedMem2[blockDim.x - 1]);
    }
    __syncthreads();

    // Store the results
    extern __shared__ float sharedMem3[];
    sharedMem3[threadIdx.x] = r3;
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        seed[global_idx + 5] = static_cast<unsigned int>(sharedMem3[blockDim.x - 1]);
    }
}
