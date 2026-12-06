// task: 2D inverse Db4 DWT with zero-padding boundary (float, row-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input/output 2D array of floats, dimensions [height][width]
// bounds: height and width must be multiples of 4 for proper DWT processing
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16
extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    // Zero-padding boundary conditions
    float x0 = (idx - 3 < 0) ? 0.0f : data[(blockIdx.y * width + idx - 3)];
    float x1 = (idx - 2 < 0) ? 0.0f : data[(blockIdx.y * width + idx - 2)];
    float x2 = (idx - 1 < 0) ? 0.0f : data[(blockIdx.y * width + idx - 1)];
    float x3 = data[blockIdx.y * width + idx];
    float x4 = (idx + 1 >= width) ? 0.0f : data[(blockIdx.y * width + idx + 1)];
    float x5 = (idx + 2 >= width) ? 0.0f : data[(blockIdx.y * width + idx + 2)];
    float x6 = (idx + 3 >= width) ? 0.0f : data[(blockIdx.y * width + idx + 3)];

    // Apply inverse Db4 DWT
    float c0 = -x0 + 9 * x1 - 45 * x2 + 121 * x3 - 153 * x4 + 99 * x5 - 33 * x6;
    float c1 = 4 * x0 - 28 * x1 + 100 * x2 - 248 * x3 + 368 * x4 - 332 * x5 + 108 * x6;
    float c2 = -6 * x0 + 56 * x1 - 220 * x2 + 576 * x3 - 928 * x4 + 748 * x5 - 240 * x6;
    float c3 = 16 * x0 - 112 * x1 + 448 * x2 - 1232 * x3 + 2048 * x4 - 1792 * x5 + 576 * x6;

    // Write back the transformed values
    data[blockIdx.y * width + idx + 1] = c0; // Out-of-bounds write: accessing idx+1 instead of idx
}
