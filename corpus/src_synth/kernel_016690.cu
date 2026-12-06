// task: Update `int` agent's `int2` grid position based on movement event, checking for `bool` boundary conditions.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void update_position(int& pos_x, int& pos_y, const bool& x_boundary, const bool& y_boundary) {
    if (x_boundary) {
        pos_x = 0;
    } else {
        pos_x += 1;
    }
    if (y_boundary) {
        pos_y = 0;
    } else {
        pos_y += 1;
    }
}

extern "C" __global__ void kernel_entry(int* positions, bool* x_boundaries, bool* y_boundaries, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    // Remove the syncthreads to introduce a raw race
    update_position(positions[idx * 2], positions[idx * 2 + 1], x_boundaries[idx], y_boundaries[idx]);
}
