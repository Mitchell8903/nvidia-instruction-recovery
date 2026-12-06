// task: 2D inverse Db4 DWT with fused dequantization from int8 (int8 input)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: Input data in int8 format, out_data: Output data in float format
// bounds: gridDim.x * blockDim.x rows, gridDim.y * blockDim.y columns
// launch: 1D grid of blocks, each block processes a row

__device__ float inverse_db4(float x) {
    const float a = 0.70710678f;
    const float b = -0.50000000f;
    const float c = 0.29289322f;
    return (x * a + b) * c;
}

extern "C" __global__ void kernel_entry(const int8_t* in_data, float* out_data, int width, int height) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;

    for (int col = 0; col < width; ++col) {
        int idx = row * width + col;
        out_data[idx] = inverse_db4(static_cast<float>(in_data[idx])); // OOB read here
    }
}
