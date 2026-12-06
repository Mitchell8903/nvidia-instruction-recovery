// task: Perform tensor contraction (A_ijkl * B_klmn -> C_ijmn) using shared memory tiling for large tensors, double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input tensor of size (i,j,k,l), B - input tensor of size (k,m,n), C - output tensor of size (i,j,m,n)
// bounds: i, j, k, l, m, n are positive integers
// launch: gridDim.x * blockDim.x >= i, gridDim.y * blockDim.y >= j, gridDim.z * blockDim.z >= m * n

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int i, int j, int k, int l, int m, int n) {
    const int tile_size = 16;
    __shared__ double shared_A[tile_size][tile_size];
    __shared__ double shared_B[tile_size][tile_size];

    long long ii = blockIdx.x * blockDim.x + threadIdx.x;
    long long jj = blockIdx.y * blockDim.y + threadIdx.y;
    long long kk = blockIdx.z / (m * n) * blockDim.z + threadIdx.z / (n);
    long long mm = blockIdx.z % (m * n) / n * blockDim.z % (n) + threadIdx.z % n;

    double C_value = 0.0;

    for (int lk = 0; lk < ((l + tile_size - 1) / tile_size); ++lk) {
        long long ak = kk * k + lk * tile_size;
        long long bk = kk * l + lk * tile_size;

        if (ak + threadIdx.x < i && ak + threadIdx.x < i && bk + threadIdx.y < l) {
            shared_A[threadIdx.x][threadIdx.y] = A[(ak + threadIdx.x) * j * k * l + jj * k * l + (bk + threadIdx.y)];
        } else {
            shared_A[threadIdx.x][threadIdx.y] = 0.0;
        }

        if (bk + threadIdx.x < k && bk + threadIdx.x < k && ak + threadIdx.y < i) {
            shared_B[threadIdx.x][threadIdx.y] = B[(bk + threadIdx.x) * m * n + mm * n + (ak + threadIdx.y)];
        } else {
            shared_B[threadIdx.x][threadIdx.y] = 0.0;
        }

        __syncthreads();

        for (int lk2 = 0; lk2 < tile_size; ++lk2) {
            C_value += shared_A[threadIdx.x][lk2] * shared_B[lk2][threadIdx.y + 1]; // Injected out-of-bounds read
        }

        __syncthreads();
    }

    if (ii < i && jj < j && mm < m * n) {
        C[ii * j * m * n + jj * m * n + mm] = C_value;
    }
}
