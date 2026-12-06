// task: Find nearest neighbor agent for each agent (brute force, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   agents_ptr [pointer to array of agents], num_agents [number of agents]
// bounds: num_agents > 0, agents_ptr points to a valid array of floats with at least 3 * num_agents elements
// launch: gridDim.x = (num_agents + blockDim.x - 1) / blockDim.x, blockDim.x >= 1

extern "C" __global__ void kernel_entry(float* agents_ptr, int num_agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    float min_distance = __FLT_MAX__;
    int nearest_neighbor = -1;

    for (int j = 0; j < num_agents; ++j) {
        if (j == idx) continue;

        // Calculate Euclidean distance in 3D
        float dx = agents_ptr[3 * idx + 0] - agents_ptr[3 * j + 0];
        float dy = agents_ptr[3 * idx + 1] - agents_ptr[3 * j + 1];
        float dz = agents_ptr[3 * idx + 2] - agents_ptr[3 * j + 2];
        float distance = dx * dx + dy * dy + dz * dz;

        if (distance < min_distance) {
            min_distance = distance;
            nearest_neighbor = j;
        }
    }

    // Store the result
    agents_ptr[num_agents + idx] = nearest_neighbor; // Injection: out-of-bounds write here
}
