// task: Fused aHash: grayscale, resize 1024x768 to 8x8, mean, binarize, pack (uint8_t)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data: input 1024x768 grayscale image data (char*), dst_data: output 8x8 binary image data (char*)
// bounds: src_data must be of size 1024x768, dst_data must be of size 8x8
// launch: gridDim.x * blockDim.x should equal 64, gridDim.y * blockDim.y should equal 64

extern "C" __global__ void kernel_entry(char* src_data, char* dst_data) {
    const int width = 1024;
    const int height = 768;
    const int output_width = 8;
    const int output_height = 8;

    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Grayscale conversion and resizing
    const int src_idx = y * width + x;
    char gray_value = src_data[src_idx];

    // Mean calculation for the 128x128 block
    long long mean = 0;
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            const int src_block_idx = (y * 128 + i) * width + (x * 128 + j);
            mean += src_data[src_block_idx];
        }
    }

    mean /= 16384;

    // Binarize the pixel
    char bin_value = (gray_value > mean) ? 255 : 0;

    // Pack the binary value into the output array
    const int dst_x = x / 128;
    const int dst_y = y / 128;
    const long long dst_idx = dst_y * output_width + dst_x;
    char* packed_value = reinterpret_cast<char*>(dst_data) + dst_idx;

    if (x % 128 < 8 && y % 128 < 8) {
        *packed_value |= (bin_value << ((7 - (x % 128)) / 4));
    }
}
