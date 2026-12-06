// task: Reduce `float` health points of an `int` entity, ensuring it doesn't go below zero (`atomicMin` with 0.0f)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float value) {
    return max(value, 0.0f);
}

extern "C" __global__ void kernel_entry(int* healthPoints, float* damage, int numEntities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numEntities) return;

    if (threadIdx.x < 32) { // divergent_thread vulnerability
        atomicSub(&healthPoints[idx], clamp(damage[idx]));
    }
}
