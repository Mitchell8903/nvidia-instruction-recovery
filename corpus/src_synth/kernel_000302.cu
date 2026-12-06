// task: Element-wise matrix convert (B[i][j]=(int)A[i][j]) float to int
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, int* B, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)rows * cols) {
        int i = idx / cols;
        int j = idx % cols;
        B[i * cols + j] = static_cast<int>(A[i * cols + j + 1]); // Out-of-bounds read
    }
}
