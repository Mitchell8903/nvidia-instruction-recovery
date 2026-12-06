// task: Calculate the minimum distance between a robot and a set of moving obstacles (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   robot_pos - current position of the robot as float array [x, y]
// bounds: robot_pos array has at least 2 elements
// launch: any grid/block configuration
extern "C" __global__ void kernel_entry(float* robot_pos, float* obstacle_positions, float* distances, int num_obstacles) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_obstacles) return;

    float min_distance = 99999.0f; // Initialize with a large number
    for (int i = 0; i <= 2; ++i) { // Change from < 2 to <= 2
        const float dx = robot_pos[i] - obstacle_positions[global_id * 2 + i]; // No change here
        __syncthreads();
        min_distance = fmin(min_distance, sqrt(dx * dx));
    }
    distances[global_id] = min_distance;
}
