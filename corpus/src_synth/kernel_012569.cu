// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with explicit shared memory for output y)
// injection_type: safe

#include <cuda_runtime.h>

// args:   y - output vector, x - input vector, A_vals - CSR values, A_rowPtr - CSR row pointers, A_colInd - CSR column indices, n - size of the vectors/matrix
// bounds: n > 0, len(A_vals) == len(A_colInd) == nnz (number of non-zero elements), 0 <= A_colInd[i] < n for all i
// launch: gridDim.x * blockDim.x >= n

__device__ void smem_write(float* smem, int idx, float value) {
    if (idx < blockDim.x) {
        smem[idx] = value;
    }
}

__device__ float smem_read(float* smem, int idx) {
    return __shfl_sync(0xffffffff, smem[idx], 0);
}

extern "C" __global__ void kernel_entry(float* y, const float* x, const float* A_vals, const int* A_rowPtr, const int* A_colInd, int n) {
    __shared__ float s_y[256];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    float accum = 0.0f;

    if (row < n) {
        for (int i = A_rowPtr[row]; i < A_rowPtr[row + 1]; ++i) {
            accum += A_vals[i] * x[A_colInd[i]];
        }
    }

    smem_write(s_y, threadIdx.x, accum);
    __syncthreads();

    int lane = threadIdx.x & 0x3f;
    int stride = 64;

    while (stride > 1) {
        if (lane < stride / 2) {
            accum += smem_read(s_y, threadIdx.x + stride / 2);
        }
        __syncthreads();
        stride >>= 1;
    }

    if (lane == 0) {
        y[row] = accum;
    }
}
