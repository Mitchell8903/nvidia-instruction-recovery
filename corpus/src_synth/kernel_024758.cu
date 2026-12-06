// task: Compute multiple output regression predictions (Y = XW) for float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(const float* x, const float* w, int m) {
    float sum = 0.0f;
    for (int i = 0; i < m; ++i) {
        sum += x[i] * w[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* X, float* Y, const float* W, int N, int M) {
    int rowId = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed the if (rowId < N) guard
    Y[rowId] = dotProduct(&X[rowId * M], W, M);
}
