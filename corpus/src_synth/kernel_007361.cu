// task: Compute the maximum velocity magnitude in the domain (float, warp-level reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* velocities - input array of velocities
// bounds: velocities points to a valid memory region with length >= blockDim.x * gridDim.x * 3
// launch: gridDim.x and blockDim.x must be powers of two

__device__ float warpReduceMax(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* velocities, float* maxVelocity) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float localMax = -1.0f;

    if (idx < 3 * blockDim.x * gridDim.x) {
        float vx = velocities[3 * idx]; // original
        float vy = velocities[3 * idx + 1];
        float vz = velocities[3 * idx + 2];
        float magnitude = sqrtf(vx * vx + vy * vy + vz * vz);
        localMax = fmaxf(localMax, magnitude);
    }

    __shared__ float sharedMax[32];

    int tid = threadIdx.x;
    if (tid < blockDim.x / 32) {
        sharedMax[tid] = warpReduceMax(localMax);
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 1; i < blockDim.x / 32; ++i) {
            sharedMax[0] = fmaxf(sharedMax[0], sharedMax[i]);
        }
        atomicExch(maxVelocity, fmaxf(*maxVelocity, sharedMax[0]));
    }
}
