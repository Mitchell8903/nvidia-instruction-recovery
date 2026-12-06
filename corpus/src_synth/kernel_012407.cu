// task: Sparse matrix-vector multiply (DENSE as sparse, float, y=A*x, iterate non-zeros only)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input dense matrix in row-major order, x: input vector, y: output vector
// bounds: A is MxN, x is N, y is M
// launch: gridDim.x = (M + 255) / 256, blockDim.x = 256

__device__ float dotProduct(const float* row, const float* vec, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += row[i] * vec[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float result = dotProduct(A + row * N, x, N);
        y[row] = result;  // Injected WAW data race by replacing atomicAdd with a plain write
    }
}
