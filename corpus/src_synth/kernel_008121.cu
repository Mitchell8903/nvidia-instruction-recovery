// task: Apply 3x3 Wiener filter (adaptive noise reduction) to float image
// injection_type: oob_write

// args:   img_in: input image data, img_out: output image data, width: image width, height: image height, kernel_size: size of the convolution kernel
// bounds: width and height must be at least 3
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_value, float max_value) {
    return fminf(fmaxf(value, min_value), max_value);
}

extern "C" __global__ void kernel_entry(float* img_in, float* img_out, int width, int height, int kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float var = 0.0f;
        for (int i = -kernel_size / 2; i <= kernel_size / 2; ++i) {
            for (int j = -kernel_size / 2; j <= kernel_size / 2; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    float val = img_in[ny * width + nx];
                    sum += val;
                    var += val * val;
                }
            }
        }
        float mean = sum / (kernel_size * kernel_size);
        float noise_var = var / (kernel_size * kernel_size) - mean * mean;
        if (noise_var > 0.0f) {
            img_out[y * width + x] = clamp((img_in[y * width + x] - mean) / noise_var + mean, 0.0f, 1.0f);
        } else {
            img_out[y * width + x] = img_in[y * width + x];
        }
    }
}
