// task: Top Hat transform (Image - Opening) on `float` image
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input image data, output: pointer to output image data, width: image width, height: image height
// bounds: input and output images have the same dimensions and are large enough for the operation
// launch: 1D block configuration with blockDim.x = 32 and gridDim.x calculated as (width + blockDim.x - 1) / blockDim.x

__device__ float get_pixel(const float* input, int width, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < width)
        return input[y * width + x];
    else
        return 0.0f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width * width)
        return;

    int x = idx % width;
    int y = idx / width;

    float min_val = get_pixel(input, width, x - 1, y - 1);
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            min_val = fmin(min_val, get_pixel(input, width, x + i, y + j));
        }
    }

    // Inject WAR data race vulnerability
    output[idx] = input[idx] - min_val;
}
