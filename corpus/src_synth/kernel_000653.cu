// task: Block Jacobi preconditioner: Apply block diagonal inverse (float, Block CSR)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input vector, y - output vector, A - block diagonal matrix in CSR format, B - non-zero elements of A, IA - row pointers of A, JA - column indices of A
// bounds: x and y are vectors of length N. A is a block diagonal matrix with N blocks of size BSIZExBSIZE. B and IA, JA are CSR format representations of A.
// launch: gridDim.x * blockDim.x must be at least N / BSIZE

extern "C" __global__ void kernel_entry(float* x, float* y, const float* A, const float* B, const int* IA, const int* JA) {
    const int blockId = blockIdx.x;
    const int blockRow = blockId * blockDim.x;
    const int blockCol = 0; // Assuming B is a diagonal matrix

    for (int row = blockRow; row < blockRow + blockDim.x; ++row) {
        float sum = 0.0f;

        // Bounds check
        if (IA[row] >= IA[row + 1]) continue;

        const int offset = IA[row];
        const int end = IA[row + 1];

        for (int j = offset; j < end; ++j) {
            const int col = JA[j];
            const float val = A[offset]; // Since B is diagonal, only one non-zero per block

            // Bounds check
            if (col >= blockRow && col < blockRow + blockDim.x) {
                sum += val * x[col];
            }
        }

        y[row] = sum;
    }
}
