// task: Max reduction of force magnitude using `atomicMax` (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float reduceMax(float* data, int n) {
    __shared__ float sdata[512];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = -1.0f; // Initialize to a small value
    }
    // Removed __syncthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    return tid == 0 ? sdata[0] : -1.0f;
}

extern "C" __global__ void kernel_entry(float* output, const float* forces, int numForces) {
    *output = reduceMax((float*)forces, numForces);
}
