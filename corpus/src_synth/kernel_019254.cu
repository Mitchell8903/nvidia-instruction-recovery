// task: Cost aggregation with L1 norm (float, 5x5 window)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data, window_size: size of the L1 window, output: aggregated cost
// bounds: input is a 2D array with dimensions at least window_size x window_size
// launch: gridDim.x = (width + window_size - 1) / window_size, gridDim.y = (height + window_size - 1) / window_size, blockDim.x = blockDim.y = window_size
extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output, int window_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float l1_norm = 0.0f;
    for (int i = -window_size / 2; i <= window_size / 2; ++i) {
        for (int j = -window_size / 2; j <= window_size / 2; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                l1_norm += fabsf(input[ny * width + nx]); // Original line
                // l1_norm += fabsf(input[ny * width + nx + 1]); // Injected oob_read vulnerability
            }
        }
    }

    output[y * width + x] = l1_norm;
}
