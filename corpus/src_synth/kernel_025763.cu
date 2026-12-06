// task: Generate Chi-squared doubles (df) using Gamma samples per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *gamma_samples, double *chi_squared, int df) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= blockDim.x * gridDim.x) return;

    double sum = 0.0;
    for (int i = 0; i <= df; ++i) { // Out-of-bounds read here
        sum += gamma_samples[tid * df + i] / df;
    }

    chi_squared[tid] = sum;
}
