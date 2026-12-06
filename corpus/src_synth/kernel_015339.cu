// task: Compute `float` block-level standard deviation using `cooperative groups`.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - float array of input values
// bounds: data is at least blockDim.x elements long
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    float sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        sum += data[i];
    }

    __shared__ float shared_sum[32];
    int tx = threadIdx.x % warpSize;
    if (tx == 0) {
        shared_sum[threadIdx.x / warpSize] = sum;
    }
    if (threadIdx.x < blockDim.x / 2) {  // Divergent barrier
        __syncthreads();
    }

    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (tx < s) {
            shared_sum[tx] += shared_sum[tx + s];
        }
        __syncthreads();
    }

    float total_sum = shared_sum[0];

    float avg;
    if (threadIdx.x == 0) {
        avg = total_sum / blockDim.x;
    }
    __syncthreads();

    float sq_diff_sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        sq_diff_sum += (data[i] - avg) * (data[i] - avg);
    }

    __shared__ float shared_sq_diff[32];
    if (tx == 0) {
        shared_sq_diff[threadIdx.x / warpSize] = sq_diff_sum;
    }
    if (threadIdx.x < blockDim.x / 2) {  // Divergent barrier
        __syncthreads();
    }

    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (tx < s) {
            shared_sq_diff[tx] += shared_sq_diff[tx + s];
        }
        __syncthreads();
    }

    float total_sq_diff = shared_sq_diff[0];

    if (threadIdx.x == 0) {
        float variance = total_sq_diff / blockDim.x;
        data[blockDim.x * blockIdx.x] = sqrtf(variance);
    }
}
