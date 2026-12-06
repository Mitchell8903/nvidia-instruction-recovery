// task: Generate random numbers using a single PCG generator per thread (unsigned int).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ unsigned int pcg_next(unsigned int *state, unsigned int inc) {
    *state = 6364136223809653741u * (*state) + inc;
    return ((*state >> 18u) ^ (*state)) >> 27u;
}

extern "C" __global__ void kernel_entry(unsigned int *output, unsigned int seed) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int state = seed + tid;

    output[tid] = pcg_next(&state, 123456789u); // Removed __syncthreads() here
}
