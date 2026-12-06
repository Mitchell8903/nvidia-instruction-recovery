// task: Apply periodic boundary conditions to agent positions (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define X_MAX 1024
#define Y_MAX 768

__device__ float clamp(float x, float min_val, float max_val) {
    return fmaxf(fminf(x, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* positions, int num_agents, float grid_size) {
    const int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= num_agents) return;

    float& x = positions[agent_idx * 2];
    float& y = positions[agent_idx * 2 + 1];

    x = clamp(x, 0.0f, grid_size);
    y = clamp(y, 0.0f, grid_size);

    if (x >= grid_size) {
        x -= grid_size;
    }
    if (y >= grid_size) {
        y -= grid_size;
    }

    // Apply periodic boundary conditions
    __syncthreads(); // Remove this synchronization barrier
    x = fmod(x, grid_size);
    y = fmod(y, grid_size);
}
