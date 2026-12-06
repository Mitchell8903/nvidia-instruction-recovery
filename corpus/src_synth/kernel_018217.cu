// task: Generate image patch for descriptor computation (float32, 64x64, bilinear interp)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* img_data, float* patch_data, int rows, int cols) {
    const int patch_width = 64;
    const int patch_height = 64;
    const int patch_size = patch_width * patch_height;

    // Calculate patch index and coordinates
    const int patch_idx = blockIdx.x + blockIdx.y * gridDim.x;
    const float x_center = patch_idx % (rows / patch_width) * patch_width + patch_width / 2.0f;
    const float y_center = patch_idx / (rows / patch_width) * patch_height + patch_height / 2.0f;

    // Calculate bilinear interpolation offsets
    const int x_left = floorf(x_center);
    const int x_right = ceilf(x_center);
    const int y_top = floorf(y_center);
    const int y_bottom = ceilf(y_center);

    // Calculate weights for interpolation
    const float weight_xl = x_right - x_center;
    const float weight_xr = x_center - x_left;
    const float weight_yt = y_bottom - y_center;
    const float weight_yb = y_center - y_top;

    // Initialize patch data
    for (int i = 0; i < patch_size; ++i) {
        patch_data[patch_idx * patch_size + i] = 0.0f;
    }

    // Removed __syncthreads() here to introduce raw data race

    // Compute patch data using bilinear interpolation
    for (int row = threadIdx.y; row < patch_height; row += blockDim.y) {
        for (int col = threadIdx.x; col < patch_width; col += blockDim.x) {
            const int x_idx = int(x_center + (col - patch_width / 2.0f));
            const int y_idx = int(y_center + (row - patch_height / 2.0f));

            if (x_idx >= 0 && x_idx < cols && y_idx >= 0 && y_idx < rows) {
                const float x = weight_xl * img_data[y_idx * cols + x_left] +
                               weight_xr * img_data[y_idx * cols + x_right];
                const float y = weight_yt * x +
                               weight_yb * img_data[(y_bottom - 1) * cols + x_idx];

                patch_data[patch_idx * patch_size + row * patch_width + col] = y;
            }
        }
    }

    __syncthreads();
}
