// task: Use __shfl_sync for sharing RNG state across a warp (uint).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(uint* rng_state) {
    uint tid = threadIdx.x;
    uint lane_id = tid % 32;

    // Initialize RNG state for each thread in a warp
    if (tid == 0) {
        rng_state[blockIdx.x * blockDim.x] = 42; // Example initial value
    }
    // Removed __syncthreads() here

    uint state = rng_state[blockIdx.x * blockDim.x + lane_id];

    // Use __shfl_sync to share the RNG state across a warp
    for (int offset = 1; offset < 32; offset *= 2) {
        uint new_state = __shfl_sync(0xFFFFFFFF, state, offset);
        if (lane_id == 0) {
            state = new_state;
        }
    }

    // Example usage of the shared RNG state
    uint result = state * lane_id + tid;

    // Store or use the result as needed
}
