// task: Batched inclusive prefix sum for multiple float arrays
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float warpPrefixSum(float value) {
    __shared__ float s_data[32];
    int tid = threadIdx.x;
    s_data[tid] = value;
    __syncthreads();

    for (int s = 1; s < 32; s <<= 1) {
        if (tid >= s)
            s_data[tid] += s_data[tid - s];
        __syncthreads();
    }

    return s_data[tid];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int count) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < count) {
        float value = input[gid];
        value += warpPrefixSum(value);
        output[gid + 1] = value; // oob write
    }
}
