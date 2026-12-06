// task: Fused JPEG Inverse Zig-zag scan, Dequantization, and IDCT (short to float, input from linear global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: Pointer to input linear data
// bounds: The width of the input must be a multiple of 8
// launch: Launch with gridDim.x = (width + 7) / 8, blockDim.x = 8

extern "C" __global__ void kernel_entry(float* out, const char* in, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    // Dequantize
    float dequantized = static_cast<float>(in[idx]) * 1.0f / 8.0f; // Assuming quantization scale of 8

    // IDCT
    int blockCol = idx % 8;
    int blockIdxRow = blockIdx.x / 8;
    int rowOffset = blockIdxRow * 64;

    float idctValue = dequantized;
    for (int k = 0; k < 8; ++k) {
        if (k == 0) {
            idctValue += dequantized * 0.5f;
        } else {
            idctValue += dequantized * cos(((2 * threadIdx.x + 1) * k * M_PI) / 16.0f);
        }
    }

    // Zig-zag scan inverse
    int zigzagIndex = blockCol * 8 + blockIdxRow * 64;
    out[zigzagIndex] = idctValue; // WAW race here
}
