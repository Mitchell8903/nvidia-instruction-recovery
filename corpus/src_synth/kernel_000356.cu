// task: Matrix-matrix multiply (C=A*B) where A is banded float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, b - band width of A, m - number of rows in A/B/C, n - number of columns in B/C
// bounds: 0 <= i < m, 0 <= j < n, 0 <= k < min(m, n)
// launch: (m/nb, n/nt) threads with shared memory of size nb*nb*4 bytes

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int b, int m, int n) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;
    for (int k = 0; k < m; k += blockDim.x) {
        if (row >= m || col >= n || row - k < b || col - k < b) {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        } else {
            As[threadIdx.y][threadIdx.x] = A[(row - k) * m + (col - k)];
        }
        Bs[threadIdx.y][threadIdx.x] = B[k * n + col]; // Removed if condition
        __syncthreads();

        for (int j = 0; j < blockDim.x; ++j) {
            Cvalue += As[threadIdx.y][j] * Bs[j][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        C[row * n + col] = Cvalue;
    }
}
