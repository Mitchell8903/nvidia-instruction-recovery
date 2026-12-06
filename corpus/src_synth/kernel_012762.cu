// task: Sparse tensor-vector multiply (3D COO, float, y=T*x, with `__shfl_down_sync` for reductions)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: float pointer to non-zero values in COO format, A_row: int pointer to row indices in COO format, A_col: int pointer to column indices in COO format, x: float pointer to input vector, y: float pointer to output vector
// bounds: A_val and A_row have the same length, A_col has the same length as A_val, x has length n, y has length m
// launch: Grid size (m+31)/32 * (n+31)/32, Block size 32x32

__device__ float reduce_add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x, float* y) {
    extern __shared__ float sdata[];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int k = A_row[row]; k < A_row[row + 1]; ++k) {
        if (A_col[k] == col) {
            sum += A_val[k] * x[col];
        }
    }

    __syncthreads(); // Move this barrier before the write
    sdata[threadIdx.y] = sum;

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s) {
            sdata[threadIdx.y] += reduce_add(sdata[threadIdx.y + s], 0.0f);
        }
        __syncthreads();
    }

    if (threadIdx.y == 0) {
        atomicAdd(&y[row], sdata[0]);
    }
}
