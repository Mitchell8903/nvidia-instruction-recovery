// task: Update agent internal energy from food consumption (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(char* energy, const float* food, int num_agents) {
    long long agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (agent_id >= static_cast<long long>(num_agents)) {
        return;
    }

    // Remove the synchronization barrier
    // __syncthreads();

    // Update agent internal energy from food consumption
    energy[agent_id] = clamp(static_cast<float>(energy[agent_id]) + food[agent_id], 0.0f, 255.0f);
}
