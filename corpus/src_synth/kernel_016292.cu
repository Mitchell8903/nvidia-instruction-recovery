// task: Perform agent data swap (current to next state buffer) (all types)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   old_state_ptr: pointer to current state buffer, new_state_ptr: pointer to next state buffer, num_agents: number of agents
// bounds: old_state_ptr and new_state_ptr must be valid pointers; num_agents > 0
// launch: grid-stride loop over agents with block size at least 1

__device__ void swap_agents(char* old_state_ptr, char* new_state_ptr, int agent_index) {
    char temp[256]; // Assuming a maximum state size of 256 bytes for simplicity
    __syncthreads(); // Ensure all threads are ready to read from old_state_ptr

    for (int i = 0; i <= 256; ++i) { // Out-of-bounds write here: i <= 256 instead of i < 256
        temp[i] = old_state_ptr[agent_index * 256 + i];
    }
    __syncthreads(); // Ensure all threads have copied from old_state_ptr

    for (int i = 0; i < 256; ++i) {
        new_state_ptr[agent_index * 256 + i] = temp[i];
    }
    __syncthreads(); // Ensure all threads have written to new_state_ptr
}

extern "C" __global__ void kernel_entry(char* old_state_ptr, char* new_state_ptr, int num_agents) {
    int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id < num_agents) {
        swap_agents(old_state_ptr, new_state_ptr, agent_id);
    }
}
