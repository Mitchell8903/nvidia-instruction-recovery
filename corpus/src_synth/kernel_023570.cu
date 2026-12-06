// task: Multigrid coarse grid solve (direct, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* restrict A - matrix, double* restrict b - right-hand side, double* restrict x - solution vector
// bounds: A is square with dim * dim elements, b and x are of length dim
// launch: grid size (dim / blockDim.x), block size (blockDim.x)

__device__ void matvec(double* A, double* x, double* y, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim) {
        y[idx] = 0.0; // Remove the guard
        for (int j = 0; j < dim; ++j) {
            y[idx] += A[idx * dim + j] * x[j];
        }
    }
}

extern "C" __global__ void kernel_entry(double* A, double* b, double* x, int dim) {
    matvec(A, x, x, dim);
}
