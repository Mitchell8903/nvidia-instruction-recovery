// task: DIA SpMV for double, with __ldg for matrix values
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to the matrix in row-major order
//        x - input vector
//        y - output vector
// bounds: A has dimensions m x n, x and y have length m
// launch: gridDim.x * blockDim.x >= n

__device__ double __ldg_double(const double* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(double* A, const double* x, double* y, int m, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double sum = 0.0;
        for (long long row = 0; row < m; ++row) {
            sum += A[row * n + idx] * __ldg_double(&x[row]);
        }
        y[idx] = sum;
    }
}
