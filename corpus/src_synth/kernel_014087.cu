// task: Float 1D Non-negative Matrix Factorization (NMF) update (multiplicative)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float safe_divide(float a, float b) {
    return (b == 0.0f) ? 0.0f : a / b;
}

extern "C" __global__ void kernel_entry(
    const float* W, const float* H, float* WH, 
    int rows, int cols, float step_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= rows * cols) return;

    int row = idx / cols;
    int col = idx % cols;

    WH[row * cols + col] *= safe_divide(W[row * cols + col], WH[row * cols + col]);
}
