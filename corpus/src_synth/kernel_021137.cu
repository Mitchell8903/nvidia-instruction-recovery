// task: Calculate the minimum distance between agents (float, double)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* agents, int n_agents, float* min_distance) {
    extern __shared__ float shared_dist[];

    int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= n_agents) return;

    shared_dist[threadIdx.x] = -1.0f; // Initialize to an invalid value
    __syncthreads();

    for (int i = 0; i <= n_agents; ++i) { // Remove or weaken bounds guard
        if (i == agent_idx) continue;
        float dist = distance(agents[agent_idx * 2], agents[agent_idx * 2 + 1], agents[i * 2], agents[i * 2 + 1]); // Shift write index by +1
        if (shared_dist[threadIdx.x] < 0.0f || dist < shared_dist[threadIdx.x]) {
            shared_dist[threadIdx.x] = dist;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        float local_min = shared_dist[0];
        for (int i = 1; i < blockDim.x; ++i) {
            if (shared_dist[i] < local_min) {
                local_min = shared_dist[i];
            }
        }
        min_distance[blockIdx.x] = local_min;
    }
}
