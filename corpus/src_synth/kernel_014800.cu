// task: Generate uniform float numbers (Xorshift32) for a fixed number of iterations per thread, writing last value.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ unsigned int xorshift32(unsigned int &state) {
    state ^= state << 13;
    state ^= state >> 17;
    return state ^ (state << 5);
}

extern "C" __global__ void kernel_entry(int iterations, unsigned int *output, const unsigned int *seeds) {
    unsigned int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int seed = seeds[thread_id];
    for (int i = 0; i < iterations; ++i) {
        seed = xorshift32(seed);
    }
    output[thread_id] = seed; // Remove __syncthreads()
}
