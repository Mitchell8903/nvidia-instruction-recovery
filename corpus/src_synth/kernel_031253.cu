// task: Block Jacobi preconditioner application (double, small block solves per thread block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, b - right-hand side, x - solution vector
// bounds: A is n x n, b and x are of size n
// launch: Grid size is (n+blockSize-1)/blockSize, block size must be a divisor of n

__device__ double dotProduct(double* a, double* b, int len) {
    double sum = 0.0;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* A, double* b, double* x, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        if (j != idx) {
            sum += A[idx * n + j] * x[j];
        }
    }

    __shared__ double aBlock[256]; // Adjust size based on block size
    int aIndex = threadIdx.x;
    aBlock[aIndex] = A[idx * n + idx];
    __syncthreads();

    sum = b[idx] - sum;
    x[idx] = sum / aBlock[aIndex];

    // Introduce out-of-bounds read
    double oobValue = A[idx * n + n]; // Shift index by +1
}
