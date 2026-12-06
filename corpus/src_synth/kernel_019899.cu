// task: Element-wise matrix multiplication (double, C=A.*B).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double multiply(double a, double b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        const long long idx = row * static_cast<long long>(width) + col;
        C[idx] = A[idx];  // Removed __syncthreads()
        C[idx] = multiply(C[idx], B[idx]);  // Moved write here
    }
}
