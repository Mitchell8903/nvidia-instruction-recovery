// task: Compute elastic constants from stress-strain relations (double, matrix inversion)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: 6x6 stress-strain matrix (input), B: 3x3 strain tensor (output)
// bounds: A is a square matrix of size 6x6, B is a square matrix of size 3x3
// launch: gridDim.x = blockDim.x * 2, blockDim.x must be a power of 2

extern "C" __global__ void kernel_entry(double* A, double* B) {
    const int idx = threadIdx.x;
    if (idx >= 9) return;

    __shared__ double sA[36];
    sA[idx] = A[idx];
    __syncthreads();

    double sB[9] = {0};
    if (idx < 9) {
        sB[idx] = sA[idx * 2 + 3];
    }
    __syncthreads();

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double sum = 0;
            for (int k = 0; k < 3; ++k) {
                sum += sB[i * 3 + k] * sA[k * 6 + j];
            }
            B[idx] = sum;
        }
    }
}
