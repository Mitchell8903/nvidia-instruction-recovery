// task: Scale an image by a factor (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index_in = y * width + x;
    const int new_width = static_cast<int>(width * scale);
    const int new_height = static_cast<int>(height * scale);

    for (int i = 0; i < new_width; ++i) {
        for (int j = 0; j < new_height; ++j) {
            const float scaled_x = x + i * width / new_width;
            const float scaled_y = y + j * height / new_height;

            int px = static_cast<int>(scaled_x);
            int py = static_cast<int>(scaled_y);

            if (px >= width || py >= height) continue;

            const int index_out = py * new_width + px;
            // Removed __syncthreads()
            output[index_out] = input[index_in];
        }
    }
}
