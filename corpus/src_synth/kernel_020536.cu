// task: Calculate S^(-1/2) for canonical orthogonalization using iterative refinement, double precision.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* S, int n) {
    __shared__ double s_val[32];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        s_val[threadIdx.x] = 0.0;
        for (int j = 0; j < n; ++j) {
            s_val[threadIdx.x] += A[idx * n + j] * A[idx * n + j];
        }
        __syncthreads();
        double sum = 0.0;
        for (int i = 0; i <= threadIdx.x + 1; ++i) { // Shifted write index by +1
            sum += s_val[i];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            S[idx] = 1.0 / sqrt(sum);
        }
    }
}
