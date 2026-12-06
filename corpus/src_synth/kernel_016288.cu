// task: Count agents within a circular region (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* agents - Pointer to agent positions (x, y pairs)
// bounds:agents array is large enough to hold all agents
// launch:N/A

extern "C" __global__ void kernel_entry(float* agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float x_center = 0.5f; // Example center x
    float y_center = 0.5f; // Example center y
    float radius = 0.25f;  // Example radius

    float agent_x = agents[idx * 2 + 0];
    float agent_y = agents[idx * 2 + 1];

    float dx = agent_x - x_center;
    float dy = agent_y - y_center;

    if (dx * dx + dy * dy <= radius * radius) {
        *(unsigned int*)0 = 1; // Vulnerable non-atomic write
    }
}
