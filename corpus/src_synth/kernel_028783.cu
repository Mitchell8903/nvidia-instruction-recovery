// task: Raster 3x3 standard deviation filter (float, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data
// bounds: input and output images have the same dimensions
// launch: gridDim.x = gridDim.y = blockDim.x = blockDim.y = 8

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        __shared__ float shared[3][3];

        // Load data into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    shared[i + 1][j + 1] = input[ny * width + nx];
                } else {
                    shared[i + 1][j + 1] = 0.0f;
                }
            }
        }

        __syncthreads();

        // Compute standard deviation
        float mean = 0.0f;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                mean += shared[i][j];
            }
        }
        mean /= 9.0f;

        float variance = 0.0f;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                variance += (shared[i][j] - mean) * (shared[i][j] - mean);
            }
        }
        variance /= 9.0f;

        output[y * width + x] = sqrtf(variance);
    }
}
