// task: Update vehicle states for a complex intersection using `atomicCAS` (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state_data: pointer to an array of current vehicle states
// bounds: state_data is at least size num_vehicles
// launch: grid_size = (num_vehicles + block_size - 1) / block_size, block_size > 0

__device__ void update_state(int* state_data, int idx, int new_state) {
    int old_state;
    do {
        old_state = state_data[idx];
    } while (!atomicCAS(&state_data[idx], old_state, new_state));
}

extern "C" __global__ void kernel_entry(int* state_data, int num_vehicles, int new_state) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    // Remove the __syncthreads() to introduce a race
    update_state(state_data, idx, new_state);
}
