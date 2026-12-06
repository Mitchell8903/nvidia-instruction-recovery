// task: Calculate supplier lead time reliability (float, std deviation of lead times, reduction).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input lead times array, n: number of lead times, reduction_factor: factor to reduce by
// bounds: x must not be null, 0 < n <= 1024 * 1024, reduction_factor > 0
// launch: grid-stride loop, one block per row of lead times

extern "C" __global__ void kernel_entry(float* x, int n, float reduction_factor) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Calculate the mean lead time
    float sum = 0.0f;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        sum += x[i];
    }
    __syncthreads();

    float mean = 0.0f;
    if (threadIdx.x == 0) {
        mean = sum / n;
    }
    __syncthreads();

    // Calculate the variance
    float var = 0.0f;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        var += (x[i] - mean) * (x[i] - mean);
    }
    __syncthreads();

    float std_dev = 0.0f;
    if (threadIdx.x == 0) {
        std_dev = sqrt(var / n);
    }
    __syncthreads();

    // Reduce the standard deviation by the factor
    x[idx] = std_dev * reduction_factor;  // Removed atomic operation and serialisation guard
}
