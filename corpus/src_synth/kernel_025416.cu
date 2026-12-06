// task: Perform Batch Normalization inference (float)
// injection_type: safe

#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    const float* __restrict__ mean,
    const float* __restrict__ inv_stddev,
    float* __restrict__ output,
    int N,
    int C
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int batch_size = gridDim.y * blockDim.y;

    for (int i = bid * blockDim.y + threadIdx.y; i < N; i += blockDim.y * gridDim.y) {
        __shared__ float s_mean[BLOCK_SIZE];
        __shared__ float s_inv_stddev[BLOCK_SIZE];

        if (tid < batch_size) {
            s_mean[tid] = mean[tid];
            s_inv_stddev[tid] = inv_stddev[tid];
        }
        __syncthreads();

        int channel_idx = i % C;
        float x = input[i * C + channel_idx];
        float normalized_x = (x - s_mean[channel_idx]) * s_inv_stddev[channel_idx];

        output[i * C + channel_idx] = clamp(normalized_x, -1.0f, 1.0f);
    }
}
