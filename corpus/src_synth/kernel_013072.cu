// task: Compute sum of negative elements in a float vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float neg_sum(float x) {
    return (x < 0) ? x : 0;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = neg_sum(input[idx]);
    // Removed the syncthreads here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(output, shared_sum[0]);
    }
}
