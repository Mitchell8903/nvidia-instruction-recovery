// task: Update vehicle states with `int8` flags for various conditions (int8)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   states: Pointer to int8_t array of vehicle states
// bounds: states is allocated and accessible within grid-stride loop bounds
// launch: One block per vehicle state; one thread per state

__device__ void updateState(char* states, long long idx) {
    if (idx < 0 || idx >= blockDim.x * gridDim.x) return;

    // Update state based on some condition
    if (states[idx] == 1) {
        states[idx] = 2;
    } else if (states[idx] == 3) {
        states[idx] = 4;
    }

    // Intentionally removed __syncthreads()
}

extern "C" __global__ void kernel_entry(char* states) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    updateState(states, idx);
}
