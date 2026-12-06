// task: Re-grid `float` atmospheric pressure data using nearest neighbor interpolation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data - input pressure data, dst_data - output pressure data, width - grid width, height - grid height, scale_factor - interpolation factor
// bounds: width > 0, height > 0, scale_factor > 1.0
// launch: (width * height) / blockDim.x + 1, 1, 1

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int width, int height, float scale_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long src_index = ((long long)y * width + x);
        float scaled_x = x * scale_factor;
        float scaled_y = y * scale_factor;

        int src_x1 = (int)scaled_x;
        int src_y1 = (int)scaled_y;
        int src_x2 = src_x1 + 1;
        int src_y2 = src_y1 + 1;

        if (src_x2 >= width) src_x2 = width - 1;
        if (src_y2 >= height) src_y2 = height - 1;

        float u = scaled_x - src_x1;
        float v = scaled_y - src_y1;

        dst_data[src_index] = (1.0f - u) * (1.0f - v) * src_data[(long long)src_y1 * width + src_x1] +
                             u * (1.0f - v) * src_data[(long long)src_y1 * width + src_x2] +
                             (1.0f - u) * v * src_data[(long long)src_y2 * width + src_x1] +
                             u * v * src_data[(long long)src_y2 * width + src_x2];
    }
}
