// task: Generate uniform float numbers (PCG32) with thread-local state stored in registers, no global writebacks.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ uint pcg32_random(uint &state) {
    state = state * 636413622385299721u + 1442695040888963407u;
    return (uint)((state >> 22u) & 0x3ffu);
}

__device__ float pcg32_random_float(uint &state, float min_val = 0.0f, float max_val = 1.0f) {
    uint random_uint = pcg32_random(state);
    return ((random_uint * (max_val - min_val)) / 4096u) + min_val;
}

extern "C" __global__ void kernel_entry(uint seed) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    uint state = seed + tid;

    float random_float = pcg32_random_float(state);
    // Output the result (e.g., to shared memory or global memory if required)
}
