// task: Update environment state based on agent property sum (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* env_state, float* agent_properties, int num_agents
// bounds: num_agents > 0
// launch: grid-stride loop; num_threads >= num_agents

__device__ void update_env_state(int* env_state, float* agent_properties, int idx) {
    int sum = 0;
    for (int i = 0; i < 4; ++i) { // change to i <= 4
        sum += static_cast<int>(agent_properties[idx * 4 + i]);
    }
    env_state[idx] = sum;
}

extern "C" __global__ void kernel_entry(int* env_state, float* agent_properties, int num_agents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    update_env_state(env_state, agent_properties, idx);
}
