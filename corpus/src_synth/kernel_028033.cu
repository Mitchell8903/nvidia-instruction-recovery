// task: White noise generation (float, per-thread PRNG)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for PRNG per thread
// bounds: none
// launch: 1D block and grid size, threads per block must be a power of two

__device__ float frand(unsigned int *seed) {
    unsigned int s = *seed;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *seed = s;
    return (s & 0x7FFFFFFF) / 8388608.0f; // Convert to [0, 1)
}

extern "C" __global__ void kernel_entry(unsigned int *seeds) {
    unsigned int seed = seeds[blockIdx.x * blockDim.x + threadIdx.x];
    float value = frand(&seed);
    // Remove __syncthreads()
    seeds[blockIdx.x * blockDim.x + threadIdx.x] = seed;
}
