// task: Cooperative group tiled matrix multiply for float (C=A*B)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A (float*): Input matrix A in global memory
//         B (float*): Input matrix B in global memory
//         C (float*): Output matrix C in global memory
// bounds: N is the size of the matrices (N x N)
// launch: 1 block per matrix tile, 32 threads per block
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const int tile_size = 32;
    const int row = blockIdx.y * tile_size + threadIdx.y;
    const int col = blockIdx.x * tile_size + threadIdx.x;

    float sum = 0.0f;

    for (int k = 0; k < N / tile_size; ++k) {
        __shared__ float As[tile_size][tile_size];
        __shared__ float Bs[tile_size][tile_size];

        const int a_row = row + k * tile_size;
        const int b_col = col + k * tile_size;

        if (a_row < N && b_col < N) {
            As[threadIdx.y][threadIdx.x] = A[a_row * N + b_col];
            Bs[threadIdx.y][threadIdx.x] = B[b_col * N + row];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int i = 0; i <= tile_size; ++i) { // Modify this line
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}
