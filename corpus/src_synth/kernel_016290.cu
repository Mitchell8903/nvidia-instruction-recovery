// task: Reinitialize agent states based on a reset condition (int)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* states, // Pointer to agent states
    int reset_condition, // Reset condition value
    int num_agents) // Number of agents
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_agents)) return;

    if (states[idx] == reset_condition) {
        states[idx + 1] = 0; // Out-of-bounds read
    }
}
