// task: Image scaling (float, bilinear interpolation, texture memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data    - input image data, 2D float array
//         out_width  - width of output image, int
//         out_height - height of output image, int
// bounds: input image dimensions must be positive and grid/block sizes must fit within device memory limits
// launch: grid dim should match (out_height, out_width) and block dim is not critical but should allow for efficient parallelism

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height, int out_width, int out_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    const float in_x = (float)x / out_width * width - 0.5f;
    const float in_y = (float)y / out_height * height - 0.5f;

    int x1 = (int)floorf(in_x);
    int x2 = x1 + 1;
    int y1 = (int)floorf(in_y);
    int y2 = y1 + 1;

    if (x1 < 0 || x2 >= width || y1 < 0 || y2 >= height) {
        out_data[y * out_width + x] = 0.0f;
        return;
    }

    const float dx = in_x - x1;
    const float dy = in_y - y1;

    // Remove __syncthreads() here
    const float v11 = in_data[y1 * width + x1];
    const float v12 = in_data[y1 * width + x2];
    const float v21 = in_data[y2 * width + x1];
    const float v22 = in_data[y2 * width + x2];

    // Swap the order of read and write
    out_data[y * out_width + x] = (1.0f - dx) * ((1.0f - dy) * v11 + dy * v21) + dx * ((1.0f - dy) * v12 + dy * v22);
}
