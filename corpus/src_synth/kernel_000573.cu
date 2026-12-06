// task: ELL SpMV for float, with predicate for padding elements
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (float): Input matrix in ELL format.
//         x (float): Input vector.
//         y (float): Output vector.
//         colPtrs (int): Column pointers for ELL format.
//         rowIndices (int): Row indices for ELL format.
//         nnz (int): Number of non-zero elements.
//         numCols (int): Number of columns in the matrix.
// launch: Grid stride loop; blocks must be multiples of the number of columns.

extern "C" __global__ void kernel_entry(
    const float* A, const float* x, float* y,
    const int* colPtrs, const int* rowIndices,
    int nnz, int numCols
) {
    __shared__ float s_A[256];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numCols) return;

    float sum = 0.0f;
    for (int i = colPtrs[idx]; i < colPtrs[idx + 1]; ++i) {
        sum += A[i] * x[rowIndices[i]];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    y[idx] = sum;
}
