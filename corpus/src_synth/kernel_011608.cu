// task: Reduction to find the max absolute difference between float values and their average
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* data - input array of floats
// bounds: data points are within [0, 1000]
// launch: at least one block per warp, threads per block is a power of two

__device__ float max_abs_diff(float a, float b) {
    return fmaxf(fabsf(a), fabsf(b));
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = fabsf(data[i]);
    } else {
        sdata[tid] = 0.0f; // padding
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max_abs_diff(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] = max_abs_diff(sdata[tid], sdata[tid + s]);
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float sum = sdata[0];
        for (int i = blockDim.x / 2; i > 32; i >>= 1) {
            sum += sdata[i];
        }
        result[blockIdx.x] = sum;
    }
}
