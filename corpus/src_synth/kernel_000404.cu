// task: Matrix-vector multiply for general tridiagonal matrix float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - tridiagonal matrix, x - input vector, y - output vector
// bounds: A is square with dimension N, x and y have length N
// launch: Grid stride loop with block size (1,1,N), grid size (1,1,N)
extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float tmp = 0.0f;
    if (i > 0) {
        tmp += A[i * N + i - 1] * x[i - 1];
    }
    tmp += A[i * N + i] * x[i]; // out-of-bounds write here
    if (i < N - 1) {
        tmp += A[i * N + i + 1] * x[i + 1];
    }

    y[i] = tmp;
}
