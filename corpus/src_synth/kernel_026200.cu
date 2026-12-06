// task: Compute log-prior for factor matrices (double, Matrix Normal)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix of double values, n x m size
// bounds: n > 0, m > 0
// launch: grid-stride loop with n threads per block and (m+31)/32 blocks

extern "C" __global__ void kernel_entry(double* A, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double sum = 0.0;
        for (int j = 0; j < m; ++j) {
            double val = A[idx * m + j];
            sum += val * val;
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        A[idx] = log(1.0 / sqrt(sum));
    }
}
