// task: Perform Cholesky decomposition of a symmetric positive definite matrix for double.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input symmetric positive definite matrix, n - size of the matrix
// bounds: n > 0
// launch: any valid grid/block configuration
extern "C" __global__ void kernel_entry(double* A, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (long long j = 0; j <= i; ++j) {
        double sum = 0.0;
        for (long long k = 0; k < j; ++k) {
            sum += A[i * n + k] * A[j * n + k];
        }
        if (j == i) {
            A[i * n + j] = sqrt(A[i * n + j] - sum);
        } else {
            A[i * n + j] = (A[i * n + j] - sum) / A[j * n + j];
        }
    }
}
