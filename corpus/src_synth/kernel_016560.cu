// task: Modify `int` agent's path in a grid, storing `int2` coordinates (global memory array)
// injection_type: safe

// args:   grid_size (size of the grid), num_agents (number of agents), path (output int2* array)
// bounds: grid_size > 0, num_agents > 0
// launch: grid_size * grid_size >= num_agents

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int2* path, const int* grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (*grid_size) * (*grid_size)) return;

    // Calculate agent's coordinates
    int x = idx % (*grid_size);
    int y = idx / (*grid_size);

    // Modify path for the agent
    path[idx].x = x;
    path[idx].y = y;
}
