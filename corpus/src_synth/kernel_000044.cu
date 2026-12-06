// task: Vector prefix sum inclusive (B[i]=sum_{j<=i} A[j]) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input array, B: output array, n: number of elements
// bounds: n > 0
// launch: grid-stride loop, block size must be power of 2

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 32; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

__device__ float blockReduce(float partialSum) {
    __shared__ float sdata[32];
    int tid = threadIdx.x & 31;
    sdata[tid] = (tid < 32) ? partialSum : 0.0f;
    // Removed the __syncthreads() here
    for (int s = 16; s > 0; s >>= 1)
        sdata[tid] += (tid >= s) ? sdata[tid - s] : 0.0f;
    return sdata[31];
}

extern "C" __global__ void kernel_entry(float* A, float* B, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    __shared__ float temp[32];
    int tid = threadIdx.x & 31;
    int i = idx * 32;

    // Load data into shared memory
    for (int j = 0; j < 32 && i + j < n; ++j)
        temp[j] = A[i + j];

    __syncthreads();

    // Compute prefix sum in shared memory
    float partialSum = 0.0f;
    for (int step = 1; step < 32; step *= 2) {
        if (tid >= step)
            temp[tid] += temp[tid - step];
        __syncthreads();
    }

    // Store result in output array
    B[idx * 32 + tid] = partialSum;
}
