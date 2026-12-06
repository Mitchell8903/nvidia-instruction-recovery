// task: Generate `int8_t` random decision for agent behavior (LCG, global memory read/write)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int8_t lcg(int32_t &seed) {
    seed = (seed * 1664525 + 1013904223) % 0x7fffffff;
    return static_cast<int8_t>(seed >> 24);
}

extern "C" __global__ void kernel_entry(int32_t *seed, int32_t agent_id, int8_t *action) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        action[idx] = lcg(seed[idx]); // Non-atomic write instead of atomicCAS
    }
}
