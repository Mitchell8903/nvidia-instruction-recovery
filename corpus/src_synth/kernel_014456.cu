// task: 2D forward Db4 DWT for a specific region of interest (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Input array of floats, size is width * height
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width / blockDim.x) + 1, gridDim.y = (height / blockDim.y) + 1

__device__ float db4_scale(float x, int scale) {
    switch (scale) {
        case -2: return -0.353553;
        case -1: return -0.816497;
        case 0:  return  0.970143;
        case 1:  return -0.101528;
        default: return 0.0f;
    }
}

__device__ float db4_filter(int i, int j, int scale) {
    switch (scale) {
        case -2:
            return (i == 0 || i == 3) && (j == 0 || j == 3) ? db4_scale(i, scale) : 0.0f;
        case -1:
            return (i == 0 || i == 3) && (j == 1 || j == 2) ? db4_scale(j, scale) : 0.0f;
        case 0:
            return (i == 1 || i == 2) && (j == 0 || j == 3) ? db4_scale(i, scale) : 0.0f;
        case 1:
            return (i == 1 || i == 2) && (j == 1 || j == 2) ? db4_scale(j, scale) : 0.0f;
        default: return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int x, int y, int w, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= w || idy >= h) return;

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int px = x + idx + i;
            int py = y + idy + j;

            if (px >= 0 && px < width && py >= 0 && py < height) {
                sum += input[py * width + px] * db4_filter(i, j, 0);
            }
        }
    }

    output[idy * w + idx] = sum;
}
