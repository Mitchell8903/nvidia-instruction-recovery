// task: Element-wise matrix-matrix modulo (COO % COO, int, C=A%B)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix in COO format, B - integer value for modulo operation, C - output matrix
// bounds: A and B have the same dimensions, C is pre-allocated with the same dimensions as A
// launch: Launch with grid size (rows / blockDim.y + 1, cols / blockDim.x + 1) and block size (blockDim.y, blockDim.x)

extern "C" __global__ void kernel_entry(int* A_val, int* B_val, int* C_val, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        int idx = row * cols + col;
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        C_val[idx] = A_val[idx] % B_val[0];
    }
}
