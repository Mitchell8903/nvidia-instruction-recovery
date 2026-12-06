// task: Calculate unique fitness values in a float population.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   population: input float array of size N
// bounds: 0 <= i < N
// launch: N threads, 1 block

extern "C" __global__ void kernel_entry(float* population) {
    long long idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    // Initialize shared memory for unique fitness values
    extern __shared__ float shared_fitness[];
    int s_idx = threadIdx.x;
    shared_fitness[s_idx] = population[idx];
    __syncthreads();

    // Perform reduction to find the unique value in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (s_idx < stride && s_idx + stride < blockDim.x) {
            shared_fitness[s_idx] = fmaxf(shared_fitness[s_idx], shared_fitness[s_idx + stride]);
        }
        __syncthreads();
    }

    // Write the unique value back to global memory
    population[0] = shared_fitness[0];  // Removed if (idx == 0) guard
}
