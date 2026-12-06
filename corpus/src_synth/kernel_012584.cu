// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with a custom reduction operator per row)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val - values of the sparse matrix (float*)
//         A_row - row indices of the sparse matrix (int*)
//         A_col - column indices of the sparse matrix (int*)
//         x     - input vector (float*)
//         y     - output vector (float*)
// bounds: A has m rows and n columns
// launch: blocks = ceil(m / blockDim.y), threadsPerBlock = blockDim.y

extern "C" __global__ void kernel_entry(
    const float* A_val, 
    const int* A_row, 
    const int* A_col, 
    const float* x, 
    float* y
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= gridDim.y * blockDim.y) return;

    __shared__ float shared_y[256];
    shared_y[threadIdx.y] = 0.0f;
    __syncthreads();

    for (int k = A_row[row]; k < A_row[row + 1]; ++k) {
        shared_y[threadIdx.y] += A_val[k] * x[A_col[k]];
    }
    __syncthreads();

    float sum = shared_y[0];
    if (threadIdx.x == 0) { // Divergent thread check
        for (int s = blockDim.y / 2; s > 0; s >>= 1) {
            if (threadIdx.y < s) sum += shared_y[threadIdx.y + s];
            __syncthreads();
        }
    }

    if (threadIdx.y == 0) y[row] = sum;
}
