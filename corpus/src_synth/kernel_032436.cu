// task: Isotope pattern matching (double, chi-squared error, batched)
// injection_type: safe

#include <cuda_runtime.h>

__device__ double compute_chi_squared(double* observed, double* expected, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = observed[i] - expected[i];
        sum += diff * diff / expected[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* d_observed, double* d_expected, double* d_results, int* d_counts, int n_isotopes, int batch_size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    double chi_squared = 0.0;
    for (int i = 0; i < n_isotopes; ++i) {
        int idx = tid * n_isotopes + i;
        double observed = d_observed[idx];
        double expected = d_expected[idx];
        chi_squared += compute_chi_squared(&observed, &expected, n_isotopes);
    }

    atomicAdd(d_results + tid, chi_squared);
}
