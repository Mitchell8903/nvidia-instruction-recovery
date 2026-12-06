// task: Detect environmental features within agent's perception range (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   env_map: int* - pointer to the environment map
//        agent_pos: int - current position of the agent
//        agent_range: int - range of the agent's perception
// bounds: env_map dimensions are known, agent_pos within valid range
// launch: grid stride loop over agent_range

__device__ bool is_within_bounds(int pos, int size) {
    return pos >= 0 && pos < size;
}

extern "C" __global__ void kernel_entry(int* env_map, int agent_pos, int agent_range) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= agent_range) {
        return;
    }

    int offset = idx - agent_range / 2;
    int new_pos = agent_pos + offset;

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    if (is_within_bounds(new_pos, gridDim.x)) {
        // Process the environmental feature at env_map[new_pos]
        // For example:
        // env_map[new_pos] = some_processing(env_map[new_pos]);
    }
}
