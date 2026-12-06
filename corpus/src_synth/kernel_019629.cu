// task: Accumulate JtJ for intrinsics (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float dot_product(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(int n, float* J, float* JtJ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_J[256];
    shared_J[threadIdx.x] = 0.0f;
    // Removed the syncthreads here to introduce WAR race
    // __syncthreads();

    for (int i = 0; i < n; ++i) {
        atomicAdd(&shared_J[threadIdx.x], dot_product(J[idx * n + i], J[i * n + idx]));
    }

    // Removed the syncthreads here to introduce WAR race
    // __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_J[threadIdx.x] += shared_J[threadIdx.x + s];
        }
        // Removed the syncthreads here to introduce WAR race
        // __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&JtJ[idx * n + idx], shared_J[0]);
    }
}
