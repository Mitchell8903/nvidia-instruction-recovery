// task: General Matrix-Vector Multiplication (GEMV), half precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order, lda - leading dimension of A,
//         x - input vector, incx - increment for x, y - output vector, incy - increment for y
// bounds: A is m x n, x length at least n*incx, y length at least m*incy
// launch: (m+31)/32 * ((n+31)/32) threads per block

extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int lda, int incx, int incy) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < lda && col < lda) {
        float sum = 0.0f;
        for (int k = 0; k < lda; ++k) {
            sum += A[row * lda + k] * x[k * incx];
        }
        __syncthreads(); // Removed sync to introduce WAR
        y[row * incy] = sum;
    }
}
