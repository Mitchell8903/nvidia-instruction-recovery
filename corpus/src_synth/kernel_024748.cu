// task: Update weights using Conjugate Gradient method iteration for double.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix of doubles (row-major), x - input vector of doubles, b - output vector of doubles, w - weights to be updated
// bounds: A is MxN, x and b are Nx1, w is Nx1 where M >= N
// launch: grid stride loop, 1 block per row of A
extern "C" __global__ void kernel_entry(double* A, double* x, double* b, double* w, int M, int N) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < M) {
        const long long row_start = tid * N;
        double dot_product = 0.0;
        for (int j = 0; j < N; ++j) {
            dot_product += A[row_start + j] * x[j];
        }
        b[tid] = dot_product;

        double update_value = 0.0;
        for (int j = 0; j <= N; ++j) { // Out-of-bounds write here
            update_value += A[row_start + j] * w[j]; // Writing to out[j]
        }
        b[tid] -= update_value;

        __syncthreads();
    }
}
