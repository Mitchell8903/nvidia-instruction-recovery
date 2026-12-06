// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with fused Leaky ReLU activation)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_idx, const int* A_row_ptr, const float* x, float* y, float alpha) {
    __shared__ float shared_x[256];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= gridDim.y * blockDim.y || row >= A_row_ptr[blockIdx.x + 1] - A_row_ptr[blockIdx.x]) return;

    int local_idx = threadIdx.x;
    if (local_idx < blockDim.x) {
        shared_x[local_idx] = x[row * blockDim.x + local_idx];
        __syncthreads();
    }

    float acc = 0.0f;
    for (int j = A_row_ptr[blockIdx.x]; j < A_row_ptr[blockIdx.x + 1]; ++j) {
        int col = A_col_idx[j];
        if (col >= row * blockDim.x && col < (row + 1) * blockDim.x) {
            acc += A_val[j] * shared_x[col % blockDim.x];
        }
    }

    __syncthreads();
    y[row * blockDim.x + threadIdx.x] = max(acc, alpha * acc);
}
