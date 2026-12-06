// task: Generate 8x8 pHash from 256x256 uint8_t image (grayscale, resize, 2D DCT, mean, binarize)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned char* input, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    // Resize 256x256 to 8x8
    const int x = idx % 8;
    const int y = idx / 8;
    const int new_idx = x * 32 + y;
    unsigned char avg = 0;
    for (int i = y * 32; i < (y + 1) * 32; ++i) {
        for (int j = x * 32; j < (x + 1) * 32; ++j) {
            avg += input[i * 256 + j];
        }
    }
    avg /= 1024;

    // 2D DCT
    float dct[8][8] = {0};
    const float sqrt_2_over_8 = 0.35355339059;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            dct[i][j] = avg * sqrt_2_over_8 * cosf((2 * idx + 1) * i * M_PI / 16.0);
            for (int k = 0; k < 8; ++k) {
                dct[i][j] += input[new_idx * 64 + k * 8 + j] *
                             cosf((2 * k + 1) * j * M_PI / 16.0);
            }
        }
    }

    // Mean
    float mean = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            mean += dct[i][j];
        }
    }
    mean /= 64;

    // Binarize
    output[idx] = mean > 0 ? 1.0f : 0.0f;
}
