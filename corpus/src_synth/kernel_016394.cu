// task: Calculate agent cohesion force using shared memory (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   agents: Pointer to array of agent positions (float), n_agents: Number of agents (int)
// bounds: agents pointer is valid for 0 <= i < n_agents
// launch: grid-stride loop over agents, block size up to 256

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* agents, int n_agents) {
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n_agents) return;

    float cohesion_force_x = 0.0f;
    float cohesion_force_y = 0.0f;
    int count = 1;

    for (int i = 0; i < n_agents; ++i) {
        if (i != gid) {
            float dx = agents[2 * i] - agents[2 * gid];
            float dy = agents[2 * i + 1] - agents[2 * gid];
            if (dx * dx + dy * dy <= 0.1f) { // Assuming a small radius for cohesion
                cohesion_force_x += dx;
                cohesion_force_y += dy;
                count++;
            }
        }
    }

    shared[tid] = sqrtf(cohesion_force_x * cohesion_force_x + cohesion_force_y * cohesion_force_y);
    // Removed __syncthreads() here to introduce WAR

    int stride = blockDim.x;
    while (stride > 1) {
        if (tid < stride / 2) {
            float other = shared[tid + stride / 2];
            shared[tid] += other;
        }
        __syncthreads();
        stride /= 2;
    }

    if (tid == 0) {
        agents[2 * gid + n_agents] = shared[0];
    }
}
