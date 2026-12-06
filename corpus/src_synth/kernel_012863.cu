// task: Global sum reduction of float vector using shared memory
// injection_type: safe

#include <cuda_runtime.h>

__device__ float sh_reduce(float* data) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = data[tid];
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n)
        sdata[tid] = data[i];
    else
        sdata[tid] = 0.0f;
    __syncthreads();

    float sum = sh_reduce(sdata);
    if (tid == 0) {
        atomicAdd(result, sum);
    }
}
