// task: Batched GEMM, C=A*B, float32, using `__vector_type` for matrix elements.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix of shape (m, k) in row-major order
//         B - input matrix of shape (k, n) in row-major order
//         C - output matrix of shape (m, n) in row-major order
// bounds: m > 0, n > 0, k > 0
// launch: gridDim.x = (m + 15) / 16; blockDim.x = 16; gridDim.y = (n + 15) / 16; blockDim.y = 16

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n, int k)
{
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;

    for (int i = 0; i < k; i += 16)
    {
        if (row < m && i + threadIdx.x < k) As[threadIdx.y][threadIdx.x] = A[row * k + i + threadIdx.x];
        else As[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < n && i + threadIdx.y < k) Bs[threadIdx.y][threadIdx.x] = B[(i + threadIdx.y) * n + col];
        else Bs[threadIdx.y][threadIdx.x] = 0.0f; // Out-of-bounds read here

        __syncthreads();

        for (int j = 0; j < 16; ++j)
        {
            Cvalue += As[threadIdx.y][j] * Bs[j][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) C[row * n + col] = Cvalue;
}
