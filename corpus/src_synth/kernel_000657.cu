// task: Sparse triangular solve (backward) for CSC matrix, level-set parallel (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: CSC matrix, x: input vector, y: output vector
// bounds: gridDim.x * blockDim.x >= number of non-zero elements in A
// launch: one thread per non-zero element in A

extern "C" __global__ void kernel_entry(float* A_val, int* A_col_ptr, int* A_row_idx, float* x, float* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < A_col_ptr[A_col_ptr[0]]) {
        int row = A_row_idx[idx];
        float val = A_val[idx];
        __syncthreads();
        y[row] -= val * x[row];  // WAW race: atomicAdd replaced with plain write
    }
}
