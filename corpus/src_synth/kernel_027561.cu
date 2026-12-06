// task: DWT 5/3 lifting scheme for 8x8 block (float, 1 level)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data[64]: Input data array of size 64 (8x8 block)
// bounds: in_data is a valid 8x8 block
// launch: any positive grid/block sizes

__device__ float clamp(float value) {
    return max(min(value, 1.0f), -1.0f);
}

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    // Lifting Scheme coefficients
    static const float h[5] = {0.03125f, -0.1875f, 0.6875f, -0.1875f, 0.03125f};
    static const float g[4] = {0.2924f, -0.4829f, 0.2924f, 0.0};

    // Indices
    int row = idx / 8;
    int col = idx % 8;

    float x0 = in_data[idx];
    float x1 = in_data[(row + 1) * 8 + col];

    // High-pass filter (g)
    float a0 = g[0] * x0 + g[1] * x1;
    float b0 = g[2] * x0 + g[3] * x1;

    // Low-pass filter (h)
    float d0 = h[0] * x0 + h[1] * a0;
    float c0 = h[2] * x0 + h[3] * a0 + h[4] * b0;

    // Clamp the values
    a0 = clamp(a0);
    b0 = clamp(b0);

    // Write back to output array
    out_data[idx] = a0;
    out_data[(row + 1) * 8 + col + 1] = b0; // OOB WRITE
}
