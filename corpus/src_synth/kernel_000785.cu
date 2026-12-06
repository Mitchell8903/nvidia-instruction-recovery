// task: Batched CSR SpMV using cudaGraph primitives (execution kernel) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values - input float array of non-zero values
//         rowPtr - input int array of row pointers
//         colInd - input int array of column indices
//         x      - input float array of vectors
//         y      - output float array of result vectors
// bounds: m = number of rows in matrix, n = number of columns in matrix, nnz = number of non-zero elements
// launch: grid size (1, 1), block size (m, 1)
extern "C" __global__ void kernel_entry(const float* values, const int* rowPtr, const int* colInd, const float* x, float* y) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= blockDim.y) return;

    float sum = 0.0f;
    for (long long k = rowPtr[row]; k < rowPtr[row + 1]; ++k) {
        sum += values[k] * x[colInd[k]];
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    y[row] = sum;
}
