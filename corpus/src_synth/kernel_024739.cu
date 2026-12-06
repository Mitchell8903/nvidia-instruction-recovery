// task: Calculate mean of `int8` residuals per batch using atomics (float accumulation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* residuals, int batch_size, float* mean) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float sum = 0.0f;
    for (int i = 0; i < 256; ++i) { // Assuming residuals are normalized to [0, 255]
        long long residual_idx = idx * 256 + i;
        if (residual_idx >= batch_size * 256) break;
        sum += static_cast<float>(static_cast<unsigned char>(residuals[residual_idx]));
    }

    __shared__ float shared_sum[32];
    shared_sum[threadIdx.x] = sum / 256.0f; // Normalize by number of residuals per batch
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Inject WAW data race by removing the conditional guard
    atomicAdd(mean, shared_sum[0]);
}
