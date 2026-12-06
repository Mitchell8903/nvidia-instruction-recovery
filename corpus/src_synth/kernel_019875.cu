// task: Normalize contracted Gaussian basis functions (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* __restrict__ basis, double* __restrict__ norms, const int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(size)) return;

    double sum = 0.0;
    for (int i = 0; i < size; ++i) {
        double diff = basis[idx] - basis[i];
        double exp_val = exp(-diff * diff);
        sum += exp_val;
    }

    norms[idx] = 1.0 / sqrt(sum);

    // Removed the __syncthreads() here
}
