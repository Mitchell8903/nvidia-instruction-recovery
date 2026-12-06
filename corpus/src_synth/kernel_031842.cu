// task: Compute space mean speed for a specific link (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: float array of speeds; n: int number of elements
// bounds: n > 0
// launch: grid-stride loop, each thread computes a part of the sum

extern "C" __global__ void kernel_entry(float* data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;

    for (int i = tid + bid * stride; i < n; i += stride) {
        local_sum += data[i];
    }

    __shared__ float shared_sum[256];
    int idx = threadIdx.x;
    shared_sum[idx] = local_sum;
    // Removed the if (idx == 0) guard
    // atomicAdd(&shared_sum[0], local_sum);

    __syncthreads();

    while (idx > 0) {
        if (idx < 128) shared_sum[idx] += shared_sum[idx + 128];
        __syncthreads();
        if (idx < 64) shared_sum[idx] += shared_sum[idx + 64];
        __syncthreads();
        if (idx < 32) shared_sum[idx] += shared_sum[idx + 32];
        __syncthreads();
        if (idx < 16) shared_sum[idx] += shared_sum[idx + 16];
        __syncthreads();
        if (idx < 8) shared_sum[idx] += shared_sum[idx + 8];
        __syncthreads();
        if (idx < 4) shared_sum[idx] += shared_sum[idx + 4];
        __syncthreads();
        if (idx < 2) shared_sum[idx] += shared_sum[idx + 2];
        __syncthreads();
        if (idx < 1) shared_sum[idx] += shared_sum[idx + 1];
        __syncthreads();
    }

    if (tid == 0) data[bid] = shared_sum[0] / n;
}
