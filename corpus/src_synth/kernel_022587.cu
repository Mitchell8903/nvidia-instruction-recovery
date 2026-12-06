// task: Reset ant's internal state variables for next iteration (float, int).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ptr_ant_state - pointer to array of ant states
// bounds: ptr_ant_state points to a valid array of size num_ants * 2 (positions and states)
// launch: grid stride, no special assumptions about block or grid sizes

extern "C" __global__ void kernel_entry(float* ptr_ant_state, int num_ants) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_ants) {
        // Reset position and state
        ptr_ant_state[idx * 2] = 0.0f; // Position
        ptr_ant_state[idx * 2 + 1] = 0; // State
    }
    __syncthreads();
}
