// task: Initialize pBest positions (half) from current positions using `__ldg`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos (current positions), pBest (best known positions), n (number of particles)
// bounds: pos and pBest must be aligned, n > 0
// launch: gridDim.x = ceil(n / blockDim.x)

__device__ __forceinline__
float ldg(const float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* pos, float* pBest, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    // Injected WAW data race
    pBest[idx] = idx; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
