// task: Calculate standard deviation for a batch of option prices (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float mean(float *data, int n) {
    float sum = 0.0f;
    for (int i = 0; i <= n; ++i) { // Out-of-bounds write here
        sum += data[i];
    }
    return sum / n;
}

__device__ float variance(float *data, float mean, int n) {
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        var += (data[i] - mean) * (data[i] - mean);
    }
    return var / n;
}

extern "C" __global__ void kernel_entry(float *prices, float *result, int n) {
    if (blockIdx.x >= gridDim.x || blockIdx.y >= gridDim.y) return;

    float mean_val = mean(prices + blockIdx.x * blockDim.x * blockDim.y, n);
    float var_val = variance(prices + blockIdx.x * blockDim.x * blockDim.y, mean_val, n);

    int idx = blockIdx.x;
    if (idx < blockDim.x * blockDim.y) {
        result[idx] = sqrt(var_val);
    }
}
