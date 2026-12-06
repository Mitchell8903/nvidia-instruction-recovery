// task: Matrix column-wise variance reduction float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float reduce_variance(float val1, float val2) {
    return __fdividef((val1 * val1 + val2 * val2), 2);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long linear_idx = global_idx * height;

    if (global_idx >= width) return;

    float sum = 0.0f;
    for (int i = 0; i <= height; ++i) { // Change '<' to '<='
        sum += input[linear_idx + i];
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = (tid < height) ? sum : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) output[global_idx] = reduce_variance(shared_sum[0], shared_sum[1]);
}
