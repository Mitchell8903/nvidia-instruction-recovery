// task: Atomic summation of joint velocity squared for energy calculation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   velocities: array of velocity vectors (char*), N: number of vectors (int)
// bounds: 0 <= i < N, each velocity vector is a float3
// launch: grid-stride loop, block size must be at least 1

__device__ float dotProduct(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(const char* velocities, int N, float* result) {
    __shared__ float sharedSum[256];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float3 vel = *(float3*)(velocities + 3 * idx);
    float velocitySquared = dotProduct(vel, vel);

    // Initialize shared memory
    sharedSum[threadIdx.x] = velocitySquared;
    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedSum[threadIdx.x] += sharedSum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result, sharedSum[0]);
    }
}
