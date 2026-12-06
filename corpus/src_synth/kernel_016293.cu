// task: Perform agent data copy (current to next state buffer) (all types)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* current_state, char* next_state, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    next_state[idx] = 'A' + threadIdx.x;  // Inject WAW race: multiple threads write to the same memory address
}
