// task: Compute SURF descriptor (integral image, float, 64-element).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* integral, float* descriptor, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    const int x = idx % 8;
    const int y = idx / 8;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            const int px = x + i;
            const int py = y + j;
            if (px >= 0 && px < width && py >= 0 && py < height) {
                sum += integral[py * width + px]; // OOB read here
            }
        }
    }

    descriptor[idx] = sum / 64.0f;
}
