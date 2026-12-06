// task: Accumulate forces into per-block shared memory and then atomically to global (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(const float* forces, float* accumulates, int numForces, int blockDim) {
    extern __shared__ float sharedAccum[];

    const long long forceIndex = blockIdx.x * blockDim + threadIdx.x;
    if (forceIndex >= numForces) return;

    float force = clamp(forces[forceIndex], 0.0f, 100.0f);
    int index = threadIdx.x;

    // Load into shared memory
    sharedAccum[index] = force;

    // Swap the order of read and write to introduce WAR data race
    __syncthreads();
    if (index < blockDim / 2) {
        sharedAccum[index] += sharedAccum[index + blockDim / 2];
    }
}
