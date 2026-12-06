// task: Matrix row-wise mean (vector B[i]=mean(A[i,:])) double
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idx = (long long)row * width;

    if (row >= height) return;

    double sum = 0.0;
    for (int col = 0; col < width; ++col) {
        sum += A[idx + col];
    }
    B[row] = sum / width;
}
