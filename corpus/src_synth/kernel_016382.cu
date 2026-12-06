// task: Update agent mental state based on environment (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   env_state: current environmental state (int)
// bounds: env_state is a valid integer within the application's defined range
// launch: 1 block, 1 thread per grid

__device__ void update_agent_state(int* agent_state, const int* env_state) {
    long long idx = threadIdx.x;

    // Bounds check for global memory access
    if (idx < 1) {
        *agent_state = *env_state;
    }

    __syncthreads();
}

extern "C" __global__ void kernel_entry(int* agent_state, const int* env_state) {
    update_agent_state(agent_state, env_state);
}
