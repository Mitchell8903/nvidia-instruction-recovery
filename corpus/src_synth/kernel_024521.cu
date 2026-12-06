// task: Compute X^T y vector for Normal Equation using double data.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args: x - input matrix of size MxN, y - input vector of size M, result - output vector of size N
// bounds: M > 0, N > 0, x and y must be aligned to double boundaries
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= M

__device__ double dotProduct(double* a, double* b, int len) {
    double sum = 0.0;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* x, double* y, double* result, int M, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < N && row < M) {
        // Remove the atomicAdd and make it a plain write
        result[col] += 0.0; // Change this line

        for (int i = 0; i < M; ++i) {
            double val = x[row * N + i];
            atomicAdd(&result[col], val * y[i]);
        }
    }
}
