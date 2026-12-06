// task: Compute variance of agent properties (float, atomic float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateVariance(float mean, const float* data, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += (data[i] - mean) * (data[i] - mean);
    }
    return sum / n;
}

extern "C" __global__ void kernel_entry(float* data, float* sum_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    // Calculate the mean
    float mean = 0.0f;
    for (long long i = 0; i < n; ++i) {
        mean += data[i];
    }
    mean /= n;

    // Calculate variance using the helper function
    *sum_out = calculateVariance(mean, data, n);

    // Introduce out-of-bounds write
    sum_out[1] = 0.0f;
}
