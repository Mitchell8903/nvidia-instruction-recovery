// task: Compute the determinant of a small square matrix (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   M - input matrix (double*), n - size of the matrix (int)
// bounds: n >= 1, M must be allocated and accessible by all threads in the grid
// launch: at least one block; number of blocks can vary but each block should handle a full row

extern "C" __global__ void kernel_entry(double* M, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double det = 1.0;
        for (int i = 1; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (j != idx) {
                    M[i * n + j] -= M[idx * n + j] * M[(i - 1) * n + idx] / M[(i - 1) * n + i];
                }
            }
        }
        det = M[n * n - 1 + idx];
        for (int i = 0; i < n; ++i) {
            if (i != idx) {
                det *= -M[i * n + idx] / M[idx * n + i];
            }
        }
        M[idx] = det;
    }
}
