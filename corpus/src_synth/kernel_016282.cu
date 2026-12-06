// task: Compute histogram of agent states (atomic int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   state_values: pointer to device array of agent states (int)
// bounds: state_values has at least gridDim.x * blockDim.x elements
// launch: any valid grid and block size

__device__ void atomic_add(int* address, int value) {
    *address += value; // Removed atomicAdd for WAW race
}

extern "C" __global__ void kernel_entry(const int* state_values, int* histogram, int num_states) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_states) {
        int state = state_values[index];
        if (state >= 0 && state < 256) {
            atomic_add(&histogram[state], 1); // WAW race here
        }
    }
}
