// task: Extract 8x8 DCT coefficients (excluding DC) and compute mean for pHash (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dct_2d(float* input, int width) {
    // DCT calculation for a single pixel
    // Simplified version without actual DCT computation for demonstration
    return input[0];
}

extern "C" __global__ void kernel_entry(float* input_image, float* output_pHash, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Extract 8x8 block
        float block[64];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                int idx = ((y + i) * width + x + j);
                block[i * 8 + j] = dct_2d(&input_image[idx], width);
            }
        }

        // Compute mean of DCT coefficients (excluding DC)
        float sum = 0.0f;
        for (int i = 1; i < 64; ++i) {
            sum += block[i];
        }
        float mean = sum / 63.0f;

        // Store pHash result
        int idx = (y / 8) * (width / 8) + x / 8;
        output_pHash[idx] = blockIdx.x;  // Removed the guard and replaced with a non-atomic write
    }
}
