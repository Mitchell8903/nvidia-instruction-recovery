// task: Bicubic 2D image interpolation with coefficients in constant memory (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_image[width * height], output_image[width * height], width, height, scale_factor
// bounds: input_image and output_image must be allocated with size >= width * height
// launch: gridDim.x = (width + 15) / 16; gridDim.y = (height + 15) / 16; blockDim.x = 16; blockDim.y = 16

extern "C" __global__ void kernel_entry(const float* input_image, float* output_image, int width, int height, float scale_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int new_width = static_cast<int>(width * scale_factor);
    const int new_height = static_cast<int>(height * scale_factor);

    float x_frac = x / static_cast<float>(scale_factor);
    float y_frac = y / static_cast<float>(scale_factor);
    int x0 = static_cast<int>(x_frac);
    int y0 = static_cast<int>(y_frac);
    float wx[4] = {1.0f, 2.0f, -2.0f, 1.0f};
    float wy[4] = {1.0f, 2.0f, -2.0f, 1.0f};

    if (x0 < 0) {
        wx[0] *= x_frac;
        wx[1] -= x_frac * 3.0f;
        wx[2] += x_frac * 3.0f;
        wx[3] *= -x_frac;
        x0 = 0;
    } else if (x0 > width - 4) {
        wx[0] *= (width - 1 - x_frac);
        wx[1] -= (width - 1 - x_frac) * 3.0f;
        wx[2] += (width - 1 - x_frac) * 3.0f;
        wx[3] *= -(width - 1 - x_frac);
        x0 = width - 4;
    }

    if (y0 < 0) {
        wy[0] *= y_frac;
        wy[1] -= y_frac * 3.0f;
        wy[2] += y_frac * 3.0f;
        wy[3] *= -y_frac;
        y0 = 0;
    } else if (y0 > height - 4) {
        wy[0] *= (height - 1 - y_frac);
        wy[1] -= (height - 1 - y_frac) * 3.0f;
        wy[2] += (height - 1 - y_frac) * 3.0f;
        wy[3] *= -(height - 1 - y_frac);
        y0 = height - 4;
    }

    float interpolated_value = 0.0f;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int index = (y0 + j) * width + x0 + i;
            interpolated_value += input_image[index] * wx[i] * wy[j];
        }
    }

    // Removed __syncthreads()
    output_image[y * new_width + x] = interpolated_value;
}
