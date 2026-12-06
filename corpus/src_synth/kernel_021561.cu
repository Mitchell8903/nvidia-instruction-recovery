// task: Evaluate int worker fitness based on discretized height level
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   worker_id: int - unique identifier for each worker
// bounds: worker_id is within [0, gridDim.x * blockDim.x)
// launch: 1D grid, 1D block

__device__ float distance_to_target(int current_level, int target_level) {
    return abs(current_level - target_level);
}

extern "C" __global__ void kernel_entry(const int* heights, const int* targets, float* fitnesses) {
    const int worker_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (worker_id >= gridDim.x * blockDim.x) return;

    const int height = heights[worker_id];
    const int target = targets[worker_id];
    
    const float dist = distance_to_target(height, target);
    fitnesses[worker_id] = 1.0f / (dist + 1.0f); // Avoid division by zero
}
