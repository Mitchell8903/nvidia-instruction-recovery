// task: Orthogonalize Kohn-Sham states using Löwdin symmetric orthogonalization (double, matrix square root)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   c_in: input coefficient matrix, c_out: output coefficient matrix, n_basis: number of basis functions
// bounds: c_in and c_out are n_basis x n_basis matrices, n_basis is a positive integer
// launch: 1D block and grid sizes should be at least n_basis to avoid bank conflicts

extern "C" __global__ void kernel_entry(double* c_in, double* c_out, int n_basis) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_basis * n_basis) return;

    long long row = idx / n_basis;
    long long col = idx % n_basis;

    if (row < n_basis && col < n_basis) {
        c_out[row * n_basis + col] = c_in[row * n_basis + col]; // Removed __syncthreads()
    }
}
