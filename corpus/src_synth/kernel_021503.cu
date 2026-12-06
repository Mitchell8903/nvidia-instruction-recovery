// task: Update float dragonfly positions using texture memory for global best food source
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dragonfly_positions: float* - Pointer to the array of dragonfly positions
// bounds: dragonfly_positions is a 1D array with size N
// launch: grid size (N + blockDim.x - 1) / blockDim.x, block size 256

extern "C" __global__ void kernel_entry(float* dragonfly_positions, float* best_food_source, int N) {
    __shared__ float shared_best_food_source;
    if (threadIdx.x == 0) {
        shared_best_food_source = best_food_source[0];
    }
    __syncthreads();

    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= N) return;

    float distance_squared = (dragonfly_positions[2 * global_index] - shared_best_food_source) * 
                           (dragonfly_positions[2 * global_index] - shared_best_food_source);
    // Update dragonfly position based on distance to best food source
    dragonfly_positions[2 * global_index + 1] += 0.1f * (shared_best_food_source - dragonfly_positions[2 * global_index + 1]);
    dragonfly_positions[2 * global_index + 1] += 0.1f * (shared_best_food_source - dragonfly_positions[2 * global_index + 1]); // OOB write
}
