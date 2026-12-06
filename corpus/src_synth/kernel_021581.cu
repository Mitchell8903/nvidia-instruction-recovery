// task: Generate pseudo-random float numbers for multiple swarm algorithms using different seeds per block
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed - seed for random number generation
// bounds: grid_size * block_size must be <= 2^31 to avoid overflow
// launch: one block per swarm, with grid size equal to the number of swarms

extern "C" __global__ void kernel_entry(int* seeds) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long seed = static_cast<long long>(seeds[idx]);
    float random_number = __int_as_float(0x3f800000 | ((seed * 1664525 + 1013904223) & 0x7fffffff));
    seeds[idx] = static_cast<int>(random_number); // Removed __syncthreads()
}
