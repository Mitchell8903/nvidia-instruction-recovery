// task: Reinitialize agent positions to specific spawn points (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   agent_positions: float pointer to store agent positions, spawn_points: const float pointer to spawn points, num_agents: int number of agents
// bounds: agent_positions must be at least num_agents * 3 in size (x, y, z), spawn_points must be at least num_agents * 3 in size (x, y, z)
// launch: gridDim.x and blockDim.x must both be powers of two

extern "C" __global__ void kernel_entry(float* agent_positions, const float* spawn_points, int num_agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_agents) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        agent_positions[idx * 3] = spawn_points[idx * 3];
        agent_positions[idx * 3 + 1] = spawn_points[idx * 3 + 1];
        agent_positions[idx * 3 + 2] = spawn_points[idx * 3 + 2];
    }
}
