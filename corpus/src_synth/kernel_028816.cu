// task: Raster nearest neighbor resampling (float, texture memory, upsampling)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data - input texture data, out_data - output texture data, width - input width, height - input height, new_width - output width, new_height - output height
// bounds: width > 0, height > 0, new_width > 0, new_height > 0
// launch: blockDim.x * blockDim.y == 16 and gridDim.x * gridDim.y == (new_width + 15) / 16 * (new_height + 15) / 16

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height, int new_width, int new_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= new_width || y >= new_height) {
        return;
    }

    const float u = static_cast<float>(x) / (new_width - 1);
    const float v = static_cast<float>(y) / (new_height - 1);

    const int x0 = static_cast<int>(u * width);
    const int y0 = static_cast<int>(v * height);

    if (x0 < 0 || x0 >= width || y0 < 0 || y0 >= height) {
        out_data[y * new_width + x] = 0.0f;
        return;
    }

    const float dx = u * width - x0;
    const float dy = v * height - y0;

    const int x1 = (x0 < width - 1) ? x0 + 1 : x0;
    const int y1 = (y0 < height - 1) ? y0 + 1 : y0;

    out_data[y * new_width + x] = 
        in_data[y0 * width + x1] * dx * (1.0f - dy) + // Swap read and write
        in_data[y0 * width + x0] * (1.0f - dx) * (1.0f - dy) +
        in_data[y1 * width + x0] * (1.0f - dx) * dy +
        in_data[y1 * width + x1] * dx * dy;
}
