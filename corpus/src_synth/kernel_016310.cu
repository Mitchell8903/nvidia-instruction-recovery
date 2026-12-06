// task: Update agent velocity based on a sensed gradient (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vel: agent velocity, grad: sensed gradient
// bounds: none
// launch: 1D block

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* vel, const float* grad, int num_agents) {
    long long agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (agent_id >= num_agents) {
        return;
    }
    
    // Introduce out-of-bounds read
    float new_vel = clamp(vel[agent_id] + grad[agent_id + 1], -1.0f, 1.0f); // Shifted by +1
    vel[agent_id] = new_vel;
}
