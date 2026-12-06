// task: Apply a global force to all agents (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* forces, int num_agents) {
    int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (agent_id >= num_agents) {
        return;
    }
    
    for (int i = 0; i < num_agents; ++i) {
        float dx = positions[2 * agent_id] - positions[2 * i];
        float dy = positions[2 * agent_id + 1] - positions[2 * i + 1];
        
        // Calculate distance squared to avoid division
        float dist_squared = dx * dx + dy * dy;
        
        if (dist_squared > 0.0f) {
            float force_magnitude = 1.0f / sqrt(dist_squared);
            
            forces[2 * agent_id] += dx * force_magnitude;
            forces[2 * agent_id + 1] += dy * force_magnitude;
        }
    }
}
