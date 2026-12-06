// task: Compute Sobel X gradient (float32, explicit __ldcs for L1 cache bypass)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sobel_x(float* img, long long idx) {
    const int x = idx % 3;
    const int y = idx / 3;
    const int w = 3;

    if (x < 2 && y < 2) {
        return (
            __ldcs(&img[(y + 1) * w + x - 1]) * (-1.0f) +
            __ldcs(&img[(y + 1) * w + x    ]) * ( 0.0f) +
            __ldcs(&img[(y + 1) * w + x + 1]) * ( 1.0f) +
            __ldcs(&img[ y     * w + x - 1]) * (-2.0f) +
            __ldcs(&img[ y     * w + x    ]) * ( 0.0f) +
            __ldcs(&img[ y     * w + x + 1]) * ( 2.0f) +
            __ldcs(&img[(y - 1) * w + x - 1]) * (-1.0f) +
            __ldcs(&img[(y - 1) * w + x    ]) * ( 0.0f) +
            __ldcs(&img[(y - 1) * w + x + 1]) * ( 1.0f)
        );
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* img, float* output, long long width, long long height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        output[idx] = sobel_x(img, idx);
    }
}
