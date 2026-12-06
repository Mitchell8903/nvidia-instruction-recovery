// task: LU decomposition: update a row based on pivot column (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input matrix (n x n), pcol: pivot column index, row: row to update, factor: scaling factor
// bounds: 0 <= pcol < n, 0 <= row < n, 0 < factor
// launch: gridDim.x * blockDim.x = n
extern "C" __global__ void kernel_entry(float* A, int pcol, int row, float factor) {
    const int n = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx == pcol) {
        A[row * n + idx] -= A[pcol * n + idx];
    } else {
        A[row * n + idx] -= factor * A[pcol * n + idx];
    }
}
