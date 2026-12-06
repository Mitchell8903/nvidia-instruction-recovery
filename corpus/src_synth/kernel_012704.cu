// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with masked vector addition (y = y + M.*(A*x)))
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_idx, const int* A_row_ptr, const float* M, const float* x, float* y, int n) {
    __shared__ float shared_x[256];
    __shared__ float shared_y[256];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        shared_x[threadIdx.x] = x[idx];
        shared_y[threadIdx.x] = y[idx];
    }
    __syncthreads();

    float result = 0.0f;
    for (int i = A_row_ptr[idx]; i < A_row_ptr[idx + 1]; ++i) {
        int j = A_col_idx[i];
        if (j >= n) continue; // Bounds check
        float val = A_val[i] * shared_x[j];
        if (M != nullptr) {
            result += val * M[j];
        } else {
            result += val;
        }
    }

    __syncthreads();
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    y[tid] = result; // Removed atomicAdd to introduce WAW data race
}
