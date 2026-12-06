// task: Apply 3x3 Box blur to float image (mean filter)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, width: image width in pixels, height: image height in pixels, output: output image data
// bounds: input and output must be of same dimensions; width and height must be positive integers
// launch: 1D grid with threads per block equal to or greater than the image width

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // bounds check

    float sum = 0.0f;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
                ++count;
            }
        }
    }

    output[y * width + x] = sum / count; // Removed __syncthreads()
}
