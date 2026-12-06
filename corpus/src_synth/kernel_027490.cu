// task: Apply HVS (Human Visual System) weighting to DCT coefficients before quantization (float, based on frequency)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_dct: input DCT coefficients, out_hvs: output HVS-weighted coefficients, width: image width, height: image height
// bounds: width and height are positive integers, width is a multiple of 8, height is a multiple of 8
// launch: gridDim.x * blockDim.x >= width / 8, gridDim.y * blockDim.y >= height / 8

extern "C" __global__ void kernel_entry(float* in_dct, float* out_hvs, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 8 || y >= height / 8) return;

    __shared__ float shared_dct[16][16];

    // Load DCT coefficients into shared memory
    const int idx = x * 8 + y * width;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            shared_dct[i][j] = in_dct[idx + i * width + j];
        }
    }
    __syncthreads();

    // Apply HVS weighting
    const float hvs_weights[16][16] = {
        {0.299, 0.587, 0.114, 0.299, 0.587, 0.114, 0.299, 0.587},
        {0.299, 0.587, 0.114, 0.299, 0.587, 0.114, 0.299, 0.587},
        {0.299, 0.587, 0.114, 0.299, 0.587, 0.114, 0.299, 0.587},
        {0.299, 0.587, 0.114, 0.299, 0.587, 0.114, 0.299, 0.587},
        {0.299, 0.587, 0.114, 0.299, 0.587, 0.114, 0.299, 0.587},
        {0.299, 0.587, 0.114, 0.299, 0.587, 0.114, 0.299, 0.587},
        {0.299, 0.587, 0.114, 0.299, 0.587, 0.114, 0.299, 0.587},
        {0.299, 0.587, 0.114, 0.299, 0.587, 0.114, 0.299, 0.587}
    };

    float hvs_weighted_dct[8][8];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            hvs_weighted_dct[i][j] = shared_dct[i][j] * hvs_weights[i][j];
        }
    }

    // Store HVS-weighted DCT coefficients back to global memory
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out_hvs[idx + i * width + j] = hvs_weighted_dct[i][j]; // Removed atomicAdd
        }
    }
}
