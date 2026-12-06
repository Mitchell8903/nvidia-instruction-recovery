// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with warp-level load balancing)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: non-zero values of the sparse matrix, A_row: row pointers, A_col: column indices, x: input vector, y: output vector
// bounds: None
// launch: grid-stride loop

__device__ float warp_reduce(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, mask);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x, float* y) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= gridDim.y * blockDim.y) return;

    float sum = 0.0f;
    for (int i = A_row[row]; i < A_row[row + 1]; ++i) { // Original: i < A_row[row + 1]
        const int col = A_col[i];
        sum += A_val[i] * x[col];
    }

    __shared__ float sdata[32];
    int tid = threadIdx.x;
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = sdata[0];
    }
}
