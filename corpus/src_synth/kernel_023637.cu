// task: Preconditioned Conjugate Gradient (PCG) matrix-vector product with diagonal preconditioner (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input vector, y - output vector, A - matrix, d - diagonal preconditioner, n - size of vectors
// bounds: n > 0, x, y, A, d are properly allocated and accessible in global memory
// launch: threadsPerBlock = 256, blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock

__device__ void matvec(double* x, double* y, double* A, double* d, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = 0.0;
        for (int j = 0; j < n; ++j) {
            y[idx] += A[idx * n + j] * x[j];
        }
        // Removed __syncthreads()
        y[idx] /= d[idx];
    }
}

extern "C" __global__ void kernel_entry(double* x, double* y, double* A, double* d, int n) {
    matvec(x, y, A, d, n);
}
