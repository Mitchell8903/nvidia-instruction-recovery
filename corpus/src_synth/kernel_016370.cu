// task: Count agents by type within a cubic region (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   count_types: number of agent types, x_min, x_max, y_min, y_max, z_min, z_max: bounds of cubic region, agents: pointer to agent data, agent_type: type of each agent
// bounds: grid and block sizes must be positive
// launch: 1D grid and block size

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(int count_types, float x_min, float x_max, float y_min, float y_max, float z_min, float z_max, float* agents, int* agent_type, int* counts) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int type = static_cast<int>(agents[idx]);
    if (type < 0 || type >= count_types) return;

    __shared__ float shared_counts[1];
    shared_counts[threadIdx.x] = 0.0f;
    __syncthreads();

    if (idx < gridDim.x * blockDim.x) {
        float x, y, z;
        // Assuming agents are stored in a way that every agent's position follows its type
        x = agents[idx + count_types];
        y = agents[idx + 2 * count_types];
        z = agents[idx + 3 * count_types];

        if (x >= x_min && x <= x_max && y >= y_min && y <= y_max && z >= z_min && z <= z_max) {
            atomicAdd(&shared_counts[0], 1.0f);
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&counts[type], static_cast<int>(shared_counts[0]));
    }
}
