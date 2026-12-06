// task: Float 2D Direct Convolution
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int width, int height, int filter_width, int filter_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
    for (int fx = -filter_width / 2; fx <= filter_width / 2; ++fx) {
        for (int fy = -filter_height / 2; fy <= filter_height / 2; ++fy) {
            int in_x = x + fx;
            int in_y = y + fy;

            if (in_x >= 0 && in_x < width && in_y >= 0 && in_y < height) {
                sum += input[in_y * width + in_x] * filter[fy * filter_width + fx];
            }
        }
    }

    // Injected WAW data race vulnerability
    output[y * width + x] = sum; // Removed atomicAdd, if guard, and replaced with plain write
}
