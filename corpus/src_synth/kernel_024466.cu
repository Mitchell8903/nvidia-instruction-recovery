// task: Bicubic 2D image interpolation for upscaling with a fixed 2x factor
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float cubicInterpolate(float *data, int width, int x, float fx) {
    int x0 = max(0, min(width - 1, (int)x));
    int x1 = max(0, min(width - 1, (int)x + 1));
    int x2 = max(0, min(width - 1, (int)x + 2));
    int x3 = max(0, min(width - 1, (int)x + 3));

    float wx0 = -(fx - x0);
    float wx1 = 1.0f + fx - x0;
    float wx2 = -(2.0f * fx - 4.5f + x0);
    float wx3 = 1.5f - fx;

    return (wx0 * data[x0] + wx1 * data[x1] + wx2 * data[x2] + wx3 * data[x3]) / 6.0f;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 2 * width || y >= 2 * height) return;

    for (int i = -1; i <= 1; ++i) {
        float fx = (x / 2.0f) + i;
        for (int j = -1; j <= 1; ++j) {
            int srcX = x / 2 + j;
            if (srcX >= width || srcX < 0) continue;

            output[y * (2 * width) + x] += cubicInterpolate(input + y * width + srcX, width, i, fx);
        }
    }

    // Removed __syncthreads()
}
