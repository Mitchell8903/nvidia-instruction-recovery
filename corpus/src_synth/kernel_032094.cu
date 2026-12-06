// task: Update vehicle states based on road segment slope (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vehicle_states: pointer to float array of vehicle states (input/output)
// bounds: vehicle_states is at least gridDim.x * blockDim.x in size
// launch: 1D launch with gridDim.x = number of vehicles, blockDim.x = 1

__device__ __forceinline__ void update_vehicle_state(float* states, int idx, float slope) {
    // Ensure we are within bounds
    if (idx < 0 || idx >= gridDim.x) return;

    // Update vehicle state based on road segment slope
    float new_state = states[idx] + slope;
    states[idx] = new_state;
}

extern "C" __global__ void kernel_entry(float* vehicle_states, float slope) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < gridDim.x / 2) { __syncthreads(); } // Introduce barrier divergence
    update_vehicle_state(vehicle_states, idx, slope);
}
