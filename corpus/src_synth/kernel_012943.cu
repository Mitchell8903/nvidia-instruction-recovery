// task: Batched matrix transpose for float (C_b[n,m]=A_b[m,n])
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_b: input matrix, C_b: output matrix, n: rows of A, m: columns of A, b: batch size
// bounds: A_b must be at least n*m*4 bytes, C_b must be at least m*n*4 bytes
// launch: gridDim.x = (n + 15) / 16 * b, blockDim.x = 16

extern "C" __global__ void kernel_entry(float* A_b, float* C_b, int n, int m, int b) {
    int batch_idx = blockIdx.x / ((n + 15) / 16);
    if (batch_idx >= b) return;

    int global_row = (blockIdx.x % ((n + 15) / 16)) * 16 + threadIdx.x;
    int global_col = blockIdx.y * 16 + threadIdx.y;

    if (global_row < n && global_col < m) {
        C_b[(global_col * n + global_row) * b] = A_b[(global_row * m + global_col) * b];
        C_b[(global_col * n + global_row) * b] += 1.0f; // Non-atomic write to introduce WAW race
    }
}
