// task: Update environment state based on agent death locations (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   env_state_ptr - pointer to the environment state array of ints
// bounds: env_state_ptr is a valid pointer, bounds checked within kernel
// launch: grid-stride loop over all elements in env_state_ptr

__device__ void update_env_state(int* env_state_ptr, int agent_death_loc) {
    if (agent_death_loc >= 0 && agent_death_loc <= *env_state_ptr) { // Injected out-of-bounds READ
        atomicAdd(&env_state_ptr[agent_death_loc], -1);
    }
}

extern "C" __global__ void kernel_entry(int* env_state_ptr, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    update_env_state(env_state_ptr, idx);
}
