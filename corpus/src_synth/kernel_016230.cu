// task: Update agents using a cell-list spatial partition (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos: agent positions [x0, y0, z0, x1, y1, z1, ...]
// bounds: grid_size must be a power of 2 for simple modulo operation
// launch: 3D grid with dimensions (grid_size / blockDim.x, grid_size / blockDim.y, grid_size / blockDim.z)
extern "C" __global__ void kernel_entry(float* pos, int num_agents, float dt, float* force) {
    const int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= num_agents) return;

    const float3 p = {pos[agent_idx * 3], pos[agent_idx * 3 + 1], pos[agent_idx * 3 + 2]};
    float3 f = {0.0f, 0.0f, 0.0f};

    const int grid_size = blockDim.x * gridDim.x;
    for (int i = agent_idx; i < num_agents; i += grid_size) {
        if (i == agent_idx) continue;

        const float3 q = {pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]};
        const float dx = p.x - q.x;
        const float dy = p.y - q.y;
        const float dz = p.z - q.z;
        const float r = sqrtf(dx * dx + dy * dy + dz * dz);

        if (r > 0.0f) {
            f.x += dx / r;
            f.y += dy / r;
            f.z += dz / r;
        }
    }

    // Removed __syncthreads()
    force[agent_idx] = f.x * dt;
    force[agent_idx + num_agents] = f.y * dt;  // Race condition here
    force[agent_idx + 2 * num_agents] = f.z * dt;
}
