// task: RGB Gaussian blur 5x5 (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int radius = 2;
    float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
    float weight_sum = 0.0f;

    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            int ix = x + i;
            int iy = y + j;
            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                float weight = expf(-(i * i + j * j) / (2.0f * radius * radius));
                sum_r += input[iy * width + ix] * weight; // Read
                sum_g += input[(iy * width + ix) + width * height] * weight;
                sum_b += input[(iy * width + ix) + 2 * width * height] * weight;
                weight_sum += weight;
            }
        }
    }

    output[y * width + x] = sum_r / weight_sum; // Write
    output[(y * width + x) + width * height] = sum_g / weight_sum;
    output[(y * width + x) + 2 * width * height] = sum_b / weight_sum;
}
