// task: Update vehicle states with specific L2 cache hints (`__ldg`) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* states - pointer to array of vehicle states, size is gridDim.x * blockDim.x
// bounds: states points to a valid array of size at least gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must be the total number of vehicles

__device__ float load_with_cache_hint(float* states, long long idx) {
    return __ldg(&states[idx]);
}

extern "C" __global__ void kernel_entry(float* states) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < gridDim.x * blockDim.x) {
        float state = load_with_cache_hint(states, global_idx);
        // Update the state with some operation
        state += 1.0f; // Example update
        states[global_idx] = state; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}
