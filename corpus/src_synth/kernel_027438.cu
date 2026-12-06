// task: JPEG progressive scan generation: extract DC coefficients from blocks (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* dc_coeffs, const char* jpeg_data, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int block_row = idx / width;
    int block_col = idx % width;

    int start_y = block_row * 8;
    int start_x = block_col * 8;

    float sum = 0.0f;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            int pixel_idx = (start_y + y) * width + start_x + x;
            sum += static_cast<float>(jpeg_data[pixel_idx]);
        }
    }

    // WAW data race introduced here
    dc_coeffs[idx] = sum / 64.0f;  // Replaced atomicAdd with a plain write
}
