// task: Generate intermediate poses for N linear trajectories (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   num_trajectories: number of linear trajectories
// bounds: num_trajectories > 0, time_steps > 0, start_points and end_points are arrays of size num_trajectories
// launch: (time_steps + block_size - 1) / block_size blocks

extern "C" __global__ void kernel_entry(int* out, const float* start_points, const float* end_points, int num_trajectories, int time_steps) {
    long long linear_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (linear_index >= static_cast<long long>(num_trajectories * time_steps)) return;

    int trajectory_idx = linear_index / time_steps;
    int time_step = linear_index % time_steps;

    float t = static_cast<float>(time_step) / (time_steps - 1);
    out[linear_index] = start_points[trajectory_idx] * (1.0f - t); // Removed atomicAdd
}
