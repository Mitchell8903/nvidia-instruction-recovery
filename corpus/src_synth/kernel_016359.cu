// task: Update agent internal hunger from energy consumption (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* agents_hunger, const float* energy_consumption, int num_agents) {
    const int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (agent_idx >= num_agents) return;

    // Assuming energy consumption is positive
    float new_hunger = clamp(agents_hunger[agent_idx] - energy_consumption[agent_idx], 0.0f, 1.0f);

    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Divergent thread
    }

    agents_hunger[agent_idx] = new_hunger;
}
