// task: Apply 3x3 Gaussian blur for float image with wrap-around padding
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input float image
//         output: pointer to output float image
//         width: width of the image in pixels
//         height: height of the image in pixels
// bounds: width and height are positive integers
// launch: 1D block, grid stride loop

__device__ float gaussian(float x) {
    return (1.0f / (2 * 3.141592653589793f)) * exp(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int i = idx / width;
    int j = idx % width;

    float sum = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            int ii = (i + di + height) % height;
            int jj = (j + dj + width) % width;

            sum += input[ii * width + jj] * gaussian(sqrtf(di * di + dj * dj));
        }
    }

    output[idx] = sum / 16.0f; // Normalize by the sum of weights
}
