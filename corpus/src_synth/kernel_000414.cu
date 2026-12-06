// task: Matrix element-wise sign (C[i][j]=sign(A[i][j])) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, C - output matrix, n - number of rows, m - number of columns
// bounds: A and C are at least n x m, n > 0, m > 0
// launch: (n+m-1)/(256) blocks, min(256, m) threads per block

__device__ __inline__ float sign(float x) {
    return (x == 0.0f) ? 0.0f : (x > 0.0f) ? 1.0f : -1.0f;
}

extern "C" __global__ void kernel_entry(const float *A, float *C, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n * m)) {
        int i = idx / m;
        int j = idx % m;
        C[i * m + j] = sign(A[i * m + j]); // Removed __syncthreads() here
    }
}
