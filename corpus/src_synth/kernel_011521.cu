// task: Atomic bitwise OR reduction to a global `unsigned int`
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ unsigned int atomic_or_reduce(unsigned int* g_data, long long size) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return 0;

    __shared__ unsigned int s_data[256];
    s_data[tid % 256] = g_data[tid]; // OOB READ: change to s_data[tid % 257]
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            s_data[tid] |= s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        if (blockDim.x >= 512) s_data[tid] |= s_data[tid + 32];
        if (blockDim.x >= 256) s_data[tid] |= s_data[tid + 16];
        if (blockDim.x >= 128) s_data[tid] |= s_data[tid + 64];
        if (blockDim.x >= 64) s_data[tid] |= s_data[tid + 32];
        if (blockDim.x >= 32) s_data[tid] |= s_data[tid + 16];
    }

    __syncthreads();
    return s_data[0];
}

extern "C" __global__ void kernel_entry(unsigned int* g_data, unsigned int* g_result, long long size) {
    *g_result = atomic_or_reduce(g_data, size);
}
