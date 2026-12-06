// task: Vector sum reduction (sum(A[i])) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float reduceBlock(const float* A, int tid) {
    __shared__ float sdata[128];
    sdata[tid] = A[tid];
    // Removed __syncthreads()

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* C, const float* A, int N) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    __shared__ float partial_sums[32];

    float sum = reduceBlock(A + bid * 128 + tid, tid);
    if (tid < 32) {
        partial_sums[tid] = sum;
        __syncthreads();
    }

    if (tid == 0) {
        float total_sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            total_sum += partial_sums[i];
        }
        atomicAdd(C, total_sum);
    }
}
