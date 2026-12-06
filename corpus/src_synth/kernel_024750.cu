// task: Compute X^T * diag(W) * y for Iteratively Reweighted Least Squares (IRLS) float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dot_product(float* x, float* y, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* w, int n, int m) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n || tid >= m) return;

    float temp = 0.0f;
    for (int i = 0; i < n; ++i) {
        temp += x[i] * w[i];
    }
    y[tid] = temp * x[tid]; // WAW race introduced here
}
