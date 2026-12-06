// task: 2D forward Db2 DWT for low-pass subband only (float, column-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float low_pass_filter(float x0, float x1, float a, float b) {
    return a * x0 + b * x1;
}

extern "C" __global__ void kernel_entry(float* src, float* dest, int strideX, int strideY) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= strideX / 2) return;

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= strideY) return;

    const int idx0 = row * strideX + 2 * col;
    const int idx1 = row * strideX + 2 * col + 1;

    float a = 0.5f, b = -0.5f; // Coefficients for low-pass filter

    dest[idx0] = low_pass_filter(src[idx0], src[idx1], a, b);
    dest[idx1 + 1] = 0.0f; // Out-of-bounds write
}
