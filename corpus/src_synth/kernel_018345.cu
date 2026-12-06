// task: Fused Conv+Bias+ReLU (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in, float* filter, float* bias, float* out, int width, int height, int channels, int kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int c = 0; c < channels; ++c) {
        for (int ky = 0; ky < kernel_size; ++ky) {
            const int in_y = y + ky - kernel_size / 2;
            if (in_y >= height || in_y < 0) continue;

            for (int kx = 0; kx < kernel_size; ++kx) {
                const int in_x = x + kx - kernel_size / 2;
                if (in_x >= width || in_x < 0) continue;

                sum += in[in_y * width * channels + in_x * channels + c] * filter[ky * kernel_size + kx];
            }
        }

        sum += bias[c];
        __threadfence(); // Replaced with nothing to allow race
        out[y * width * channels + x * channels + c] = fmaxf(0.0f, sum); // ReLU activation
    }
}
