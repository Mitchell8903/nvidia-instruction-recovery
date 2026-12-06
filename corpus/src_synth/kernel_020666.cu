// task: Compute a block of the non-adiabatic coupling matrix elements, double precision.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* d_result, const double* d_matrix1, const double* d_matrix2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    d_result[idx] = 0.0;
    for (int j = 0; j < n; ++j) {
        d_result[idx] += d_matrix1[idx * n + j] * d_matrix2[j * n + idx];
    }
    // OOB write vulnerability
    d_result[idx] = d_matrix1[idx * n + n]; // Write out of bounds
}
