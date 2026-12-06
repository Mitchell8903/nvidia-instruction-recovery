// task: Matrix element-wise division (C[i][j]=A[i][j]/B[i][j]) double
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix
// bounds: A and B must have the same dimensions
// launch: grid stride loop with bounds check
extern "C" __global__ void kernel_entry(const double *A, const double *B, double *C, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        C[idy * width + idx] = A[idy * width + idx] / B[idy * width + idx];
    }
}
