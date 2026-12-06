// task: Triangular matrix-vector multiply (Y=A*X) float, upper triangle
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A (input), X (input), Y (output)
// bounds: A is MxM, X and Y are M elements, 1 <= M <= 512
// launch: gridDim.x * blockDim.x >= M

__device__ float dot_product(const float* A, const float* X, int m) {
    float sum = 0.0f;
    for (int k = 0; k < m; ++k) {
        sum += A[k * m + k] * X[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        Y[idx] = dot_product(A + idx * M, X, M);
        __syncthreads(); // Remove this to introduce WAR race
    }
}
