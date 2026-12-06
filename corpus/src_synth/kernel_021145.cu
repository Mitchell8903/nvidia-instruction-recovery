// task: Perform a batched matrix-vector product for linear policy evaluation (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   M - number of rows in each matrix, N - number of columns in each matrix, K - number of elements in each vector, mat - input matrices, vec - input vectors, result - output results
// bounds: 0 <= M, N, K <= INT_MAX
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= K

__device__ float dotProduct(int n, const float* a, const float* b) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int M, int N, int K, const float* mat, const float* vec, float* result) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < K) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        result[row + col * M] = dotProduct(N, &mat[row * N], &vec[col]);
    }
}
