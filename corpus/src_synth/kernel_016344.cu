// task: Calculate resource generation for agents in a region (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* agents, float* resources, int num_agents, int region_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_agents) return;

    // Bounds check for agents
    if (agents[idx] < 0.0f || agents[idx] >= region_size) return;

    // Calculate resource generation based on agent position
    float gen_rate = 1.0f - agents[idx] / region_size;
    resources[idx + 1] += gen_rate * 0.1f; // Out-of-bounds write

    // Bounds check for resources
    if (resources[idx] < 0.0f) resources[idx] = 0.0f;
}
