// task: Update particle accelerations with OpenMP-like reduction (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float atomicAddFloat(float* address, float val) {
    int old = *address;
    int sum = old + val;
    while (!atomicCAS((int*)address, old, sum)) {
        old = *address;
        sum = old + val;
    }
    return (float)sum;
}

extern "C" __global__ void kernel_entry(
    float* accelerations,
    const float* forces,
    int numParticles
) {
    __shared__ float shared_forces[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < numParticles) {
        shared_forces[threadIdx.x] = forces[idx];
        __syncthreads();
    } else {
        shared_forces[threadIdx.x] = 0.0f;
    }

    float acc = 0.0f;
    for (int i = threadIdx.x; i <= numParticles; i += blockDim.x) { // Change this line
        acc += shared_forces[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAddFloat(&accelerations[blockIdx.x], acc);
    }
}
