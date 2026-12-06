// task: Calculate natural orbitals from the density matrix for post-HF analysis, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rho - input density matrix (double pointer), n - number of AO basis functions, F - output orbital coefficients (double pointer)
// bounds: 0 <= i,j,k,l < n
// launch: n threads per block, ceil(n / 32) blocks

__device__ double dot_product(double *a, double *b, int size) {
    double sum = 0.0;
    for (int k = 0; k < size; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double **rho, int n, double **F) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    for (int j = 0; j < n; ++j) {
        F[i][j] = dot_product(rho[i], rho[j], n);
    }
}
