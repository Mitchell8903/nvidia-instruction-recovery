// task: Gabor filter application (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: float pointer to input image, output: float pointer to output image, width: int, height: int, gabor_filter: float pointer to gabor filter coefficients, filter_width: int
// bounds: width > 0, height > 0, filter_width is odd and within valid range for the input dimensions
// launch: grid-stride loop over all pixels, block size depends on filter width

__device__ void apply_gabor_filter(float* __restrict__ input, float* __restrict__ output, int width, int height, const float* gabor_filter, int filter_width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float value = 0.0f;
    for (int j = -filter_width / 2; j <= filter_width / 2; ++j) {
        for (int i = -filter_width / 2; i <= filter_width / 2; ++i) {
            int fx = x + i;
            int fy = y + j;

            if (fx < 0 || fx >= width || fy < 0 || fy >= height) continue;

            int index = (j + filter_width / 2) * filter_width + (i + filter_width / 2);
            value += input[fy * width + fx] * gabor_filter[index];
        }
    }

    output[y * width + x] = value; // Out-of-bounds write: changed from [x, y] to [x, y+1]
}

extern "C" __global__ void kernel_entry(float* __restrict__ input, float* __restrict__ output, int width, int height, const float* gabor_filter, int filter_width) {
    apply_gabor_filter(input, output, width, height, gabor_filter, filter_width);
}
