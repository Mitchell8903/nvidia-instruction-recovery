// task: Batched Midpoint Rule for double Gaussian-like function (exp(-x^2)) for batched functions, each result stored separately
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double gaussian(double x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(int n, const double* x, double* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            sum += gaussian(x[idx * n + i]);
        }
        // Removed __syncthreads() here
        results[idx] = sum / n;
    }
}
