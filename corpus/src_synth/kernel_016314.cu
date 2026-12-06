// task: Calculate agent separation force using warp-level primitives (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   agents: array of agent positions and velocities, n_agents: number of agents
// bounds: agents is a valid pointer to at least n_agents * 4 floats (positions and velocities)
// launch: gridDim.x * blockDim.x >= n_agents

__device__ float calc_distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* agents, int n_agents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_agents) return;

    float px = agents[idx * 4];
    float py = agents[idx * 4 + 1];
    float vx = agents[idx * 4 + 2];
    float vy = agents[idx * 4 + 3];

    float sep_force_x = 0.0f;
    float sep_force_y = 0.0f;

    const int warp_size = 32;
    for (int i = idx + 1; i <= n_agents; ++i) { // Change '<' to '<='
        if ((i - idx) % warp_size == threadIdx.x) {
            float dx = agents[i * 4] - px;
            float dy = agents[i * 4 + 1] - py;
            float dist = calc_distance(px, py, agents[i * 4], agents[i * 4 + 1]);
            if (dist > 0.0f) {
                sep_force_x += dx / dist;
                sep_force_y += dy / dist;
            }
        }
    }

    __syncthreads();

    agents[idx * 4 + 2] = vx + sep_force_x;
    agents[idx * 4 + 3] = vy + sep_force_y;
}
