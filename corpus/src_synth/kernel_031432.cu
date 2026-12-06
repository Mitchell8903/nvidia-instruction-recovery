// task: Apply Jacobian matrix assembly for fully coupled flow (double, per cell, fill sparse matrix)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - output sparse matrix, x - input vector, n - size of vectors
// bounds: 0 <= i < n, 0 <= j < n
// launch: threads_per_block = min(256, ceil(n / grid_size.x)), grid_size.x * grid_size.y >= n

__device__ double compute_jacobian(double x1, double x2) {
    return (x1 + x2) * x1;
}

extern "C" __global__ void kernel_entry(double* A, const double* x, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n) { // Change this line to introduce the out-of-bounds read
        for (int j = 0; j < n; ++j) {
            double jacobian = compute_jacobian(x[i], x[j]);
            // Assuming A is a compressed sparse row matrix
            // For simplicity, we'll assume the row pointer and column index arrays are available
            // int* rowPtr = ...;
            // int* colIdx = ...;
            // int idx = find(A->colIdx + rowPtr[i], rowPtr[i+1] - rowPtr[i], j);
            // A->values[idx] += jacobian;

            // For demonstration, let's assume we have a linear storage for simplicity
            long long idx = i * n + j;
            atomicAdd(&A[idx], jacobian);
        }
    }

    __syncthreads();
}
