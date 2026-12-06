// task: Matrix copy (B=A) int
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int width, int height) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col <= width) { // Injected vulnerability
        B[row * width + col] = A[row * width + col];
    }
}
