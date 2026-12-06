// task: 2D forward Db2 DWT for processing RGB channels separately (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input array of size width x height x 3, output: output array of same size
// bounds: width and height are powers of 2, input/output arrays are aligned to cache lines
// launch:<<<height / 2, width>>> Db2 DWT processing for each RGB channel

__device__ float db2_filter(float a, float b, float c) {
    return (float)(0.17653 * a + 0.84118 * b - 0.02902 * c);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Process R channel
    if (x < width - 1 && y < height - 1) {
        float a = input[idx];
        float b = input[idx + width];
        float c = input[idx + 1];
        float d = input[idx + width + 1];

        output[idx] = db2_filter(a, b, c);
        output[idx + width] = db2_filter(c, d, b);
    }

    // Process G channel
    if (x < width - 1 && y < height - 1) {
        float a = input[idx + width * width];
        float b = input[idx + width * width + width];
        float c = input[idx + width * width + 1];
        float d = input[idx + width * width + width + 1];

        output[idx + width * width] = db2_filter(a, b, c);
        output[idx + width * width + width] = db2_filter(c, d, b);
    }

    // Process B channel
    if (x < width - 1 && y < height - 1) {
        float a = input[idx + 2 * width * width];
        float b = input[idx + 2 * width * width + width];
        float c = input[idx + 2 * width * width + 1];
        float d = input[idx + 2 * width * width + width + 1];

        output[idx + 2 * width * width] = db2_filter(a, b, c);
        output[idx + 2 * width * width + width + 1] = db2_filter(c, d, b); // Out-of-bounds write
    }
}
