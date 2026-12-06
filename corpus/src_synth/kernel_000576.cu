// task: HYB SpMV for float (y=A*x)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input matrix in CSR format, x: input vector, y: output vector
// bounds: A.nrows must be divisible by blockDim.y * gridDim.y
// launch: (A.nnz + blockDim.x - 1) / blockDim.x, gridDim.y, 1

__device__ float dotProduct(float* values, int* indices, int start, int end, float* x) {
    float sum = 0.0f;
    for (int i = start; i <= end; ++i) { // Change '<' to '<='
        sum += values[i] * x[indices[i]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A_values, int* A_indices, int* A_indptr, float* x, float* y, int nrows) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= nrows) return;

    int start = A_indptr[row];
    int end = A_indptr[row + 1];

    float local_y = dotProduct(A_values, A_indices, start, end, x);
    __syncthreads();

    atomicAdd(y + row, local_y);
}
