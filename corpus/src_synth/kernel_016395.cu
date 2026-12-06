// task: Calculate agent separation force using shared memory (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   agents: pointer to an array of floats representing agent positions (x, y)
// bounds: agents is at least block_size * grid_size * 2 elements long
// launch: grid_size * block_size should be equal to the number of agents

__device__ float distanceSquared(float x1, float y1, float x2, float y2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    return dx * dx + dy * dy;
}

extern "C" __global__ void kernel_entry(const float* agents, int block_size, float* separation_forces) {
    extern __shared__ float shared_agents[];

    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    int agent_index = global_id * 2;

    // Load agent positions into shared memory
    if (global_id < gridDim.x * blockDim.x) {
        shared_agents[threadIdx.x * 2] = agents[agent_index];
        shared_agents[threadIdx.x * 2 + 1] = agents[agent_index + 1];
    }

    __syncthreads();

    // Calculate separation force
    float force_x = 0.0f;
    float force_y = 0.0f;

    for (int i = 0; i < block_size * gridDim.x; ++i) {
        if (i != global_id) {
            int other_agent_index = i * 2;
            float dx = shared_agents[other_agent_index] - shared_agents[threadIdx.x * 2];
            float dy = shared_agents[other_agent_index + 1] - shared_agents[threadIdx.x * 2 + 1];
            float dist_sq = distanceSquared(dx, dy, 0.0f, 0.0f);
            if (dist_sq > 0.0f) {
                float force_magnitude = 1.0f / dist_sq;
                force_x += dx * force_magnitude; // WAW race here
                force_y += dy * force_magnitude; // WAW race here
            }
        }
    }

    __syncthreads();

    // Write result to global memory
    if (global_id < gridDim.x * blockDim.x) {
        separation_forces[agent_index] = force_x;
        separation_forces[agent_index + 1] = force_y;
    }
}
