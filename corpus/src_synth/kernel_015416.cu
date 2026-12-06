// task: Compute `double` inverse of matrix-vector product for implicit scheme.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, v - input vector, r - output result
// bounds: A is n x n, v is n, r is 1
// launch: gridDim.x * blockDim.x >= n

__device__ double dotProduct(double* A, double* v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += A[i] * v[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* A, double* v, double* r, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        r[0] = 1.0 / dotProduct(A + idx * n, v, n);
    }
}
