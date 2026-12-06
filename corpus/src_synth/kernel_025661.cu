// task: Block-wise sum reduction (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float block_reduce(float* input, int tid) {
    static __shared__ float sdata[256];
    sdata[tid] = input[tid];
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int i = bid * blockDim.x + tid;

    if (i < n) {
        float sum = block_reduce(input, i);
        if (tid == 0) {
            output[bid] = sum;
        }
    }
}
