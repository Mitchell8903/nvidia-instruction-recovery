// task: Fused residual connection and layer normalization for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input tensor, y: residual tensor, gamma: layer normalization gamma, beta: layer normalization beta
// bounds: gridDim.x * blockDim.x * 4 <= N, where N is the number of elements in x and y
// launch: N threads per block, with multiple blocks
extern "C" __global__ void kernel_entry(float* __restrict__ x, float* __restrict__ y, const float* gamma, const float* beta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform fused residual connection and layer normalization
    float mean = 0.0f;
    float var = 0.0f;
    for (int i = 0; i < 4; ++i) {
        long long elementIdx = idx * 4 + i;
        float xi = x[elementIdx];
        float yi = y[elementIdx];
        mean += xi;
        var += xi * xi;
    }
    mean /= 4.0f;
    var /= 4.0f - 1.0e-6f; // Avoid division by zero

    float normalized_xi = (x[idx] - mean) / sqrt(var);
    x[idx] = gamma[0] * normalized_xi + beta[0] + y[idx];

    // Remove the syncthreads to introduce a race condition
}
