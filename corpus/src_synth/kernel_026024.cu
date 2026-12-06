// task: Compute Cauchy log-prior for robust regression parameters (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x[] - input data points (double)
// bounds: 0 <= i < N, 0 <= j < D
// launch: grid-stride loop over (i,j), D threads per block

__device__ double cauchy_log_prior(double x) {
    const double gamma = 1.0; // scale parameter of Cauchy distribution
    return -log(1 + x * x / (gamma * gamma));
}

extern "C" __global__ void kernel_entry(
    double* dev_x, 
    double* dev_out,
    int N,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N * D) {
        long long i = idx / D;
        long long j = idx % D;
        
        // Bounds check: 0 <= i < N, 0 <= j < D
        if (i >= N || j >= D) return;

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

        dev_out[idx] = cauchy_log_prior(dev_x[idx]);
    }
}
