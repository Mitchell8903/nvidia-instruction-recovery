// task: Compute 8x8 Forward DCT coefficients for Cb plane (float, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input image data (Cb plane), output: float pointer to output DCT coefficients
// bounds: input points to an 8x8 block of Cb data, output points to space for an 8x8 block of DCT coefficients
// launch: 1D grid of 1 block with blockDim.x = 8

__device__ float dct_cos(float u, float v) {
    return cos((2 * blockIdx.x + 1 + u) * (2 * blockIdx.y + 1 + v) * M_PI / 16);
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 8 * 8) return;

    int row = idx / 8;
    int col = idx % 8;

    float coeff = dct_cos(col, row);
    float sum = 0.0f;

    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            sum += input[i * 8 + j] * dct_cos(j, col) * dct_cos(i, row);
        }
    }

    output[idx] = coeff * sum / 4;
}
