// task: Batch Normalization inference (y = gamma * (x - mean) / sqrt(variance + epsilon) + beta), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x[gridDim.x]: input data, mean[blockIdx.x], var[blockIdx.x], gamma[blockIdx.x], beta[blockIdx.x]
// bounds: gridDim.x > 0, blockIdx.x < num_batches
// launch: gridDim.x = num_batches, blockDim.x = batch_size

__device__ float safe_sqrt(float value) {
    return value > 1e-6f ? __fsqrt_rn(value) : 1e-3f;
}

extern "C" __global__ void kernel_entry(const float* x, const float* mean, const float* var, const float* gamma, const float* beta, float* y, int batch_size, int num_batches, float epsilon) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float m = mean[blockIdx.x];
        float v = var[blockIdx.x] + epsilon;
        float g = gamma[blockIdx.x];
        float b = beta[blockIdx.x];
        y[idx] = g * (x[idx] - m) / safe_sqrt(v) + b; // OOB read: x[idx]
    }
}
