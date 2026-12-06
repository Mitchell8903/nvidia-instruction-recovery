// task: Update vehicle states with `double` precision for long-term prediction (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ptr_states: pointer to array of vehicle states
// bounds: gridDim.x * blockDim.x == number of vehicles
// launch: 1D grid, 1D block

__device__ void update_state(double* state) {
    // Example update logic: add a small value for simplicity
    state[0] = 0.2; // Injected non-atomic write
}

extern "C" __global__ void kernel_entry(double* ptr_states) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        double* state = &ptr_states[idx * 3]; // Assuming each vehicle has 3 states
        update_state(state);
    }
}
