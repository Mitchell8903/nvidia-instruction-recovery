// task: Form dense Hessian for a small bundle adjustment problem (double, shared memory block).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix (row-major), b - input vector, x - output vector
// bounds: A is square, rows of A are padded to multiple of blockDim.x
// launch: gridDim.x * blockDim.x >= num_rows(A)

__device__ double dot_product(const double* a, const double* b, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* A, const double* b, double* x, int n) {
    extern __shared__ double sharedA[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n) {
        for (int i = 0; i < blockDim.x; ++i) {
            sharedA[threadIdx.x + i] = A[row * n + i];
        }
        __syncthreads();

        double temp = dot_product(sharedA, b, blockDim.x);
        if (threadIdx.x % 2 == 0) { // Divergence introduced
            x[row] = temp;
        }
    }
}
