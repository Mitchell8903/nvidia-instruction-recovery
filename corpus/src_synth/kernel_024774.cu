// task: Perform matrix square root calculation for covariance matrix (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* covariance, float* result, int n) {
    // bounds: covariance is a square matrix of size n x n
    // launch: gridDim.x * blockDim.x = n

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i <= n; ++i) { // Shift write index by +1
        sum += covariance[idx * n + i] * covariance[idx * n + i];
    }

    result[idx] = sqrt(sum);
}
