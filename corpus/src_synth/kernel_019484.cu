// task: Image structure tensor computation (float, for corner detection)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_data: input image data in float format
// bounds: src_data is a 2D array with width and height greater than 1
// launch: at least 2 blocks in x dimension, each block should have enough threads to cover the width of the image

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = static_cast<int>(idx % width);
    const int y = static_cast<int>(idx / width);

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        dst_data[idx] = 0.0f;
        return;
    }

    float gx = src_data[(y + 1) * width + x + 1] +
               2.0f * src_data[y * width + x + 1] +
               src_data[(y - 1) * width + x + 1] -
               (src_data[(y + 1) * width + x - 1] +
                2.0f * src_data[y * width + x - 1] +
                src_data[(y - 1) * width + x - 1]);

    float gy = src_data[(y + 1) * width + x] +
               2.0f * src_data[(y + 1) * width + (x + 1)] +
               src_data[(y + 1) * width + (x - 1)] -
               (src_data[(y - 1) * width + x] +
                2.0f * src_data[(y - 1) * width + (x + 1)] +
                src_data[(y - 1) * width + (x - 1)]);

    // Injected WAW data race
    dst_data[idx] = sqrt(gx * gx + gy * gy);
}
