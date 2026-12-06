// task: Evaluate float fitness for dragonfly positions
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: dragonfly position array (float)
// bounds: pos is allocated with sufficient size and zeroed out before launch
// launch: gridDim.x * blockDim.x should be greater than or equal to the number of dragons

__device__ float evaluate_fitness(const float* pos, int idx) {
    // Example fitness function: sum of squares of position components
    return pos[idx] * pos[idx];
}

extern "C" __global__ void kernel_entry(float* fitness, const float* pos, int num_dragons) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_dragons) {
        // Removed __syncthreads()
        fitness[idx] = evaluate_fitness(pos, idx);
        // Added back __syncthreads() here to correct the race
        __syncthreads();
    }
}
