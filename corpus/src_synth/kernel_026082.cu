// task: Calculate squared exponential kernel matrix for Gaussian Process (double, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   X1: pointer to first input data points array of size n x d
//         X2: pointer to second input data points array of size m x d
//         D:  pointer to distance matrix output of size n x m
//         n:  number of data points in X1
//         m:  number of data points in X2
//         d:  dimensionality of the data points
// bounds: n, m, and d must be positive integers
// launch: grid-stride loop over i from 0 to n-1, block-stride loop over j from 0 to m-1

__device__ double exp_kernel(double a, double b) {
    return exp(-a * a - b * b);
}

extern "C" __global__ void kernel_entry(const double* X1, const double* X2, double* D, int n, int m, int d) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (long long j = 0; j < m; ++j) {
        double dist = 0.0;
        for (int k = 0; k < d; ++k) {
            double diff = X1[i * d + k] - X2[j * d + k];
            dist += diff * diff;
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        D[i * m + j] = exp_kernel(dist, dist);
    }
}
