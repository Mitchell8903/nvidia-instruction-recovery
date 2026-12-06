// task: 3x3 Box blur `float` in-place with clamp-to-edge and L2 cache hint
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = -1; i <= 2; ++i) { // Change to 2
            for (int j = -1; j <= 2; ++j) {
                int px = x + i, py = y + j;
                if (px >= 0 && px < width && py >= 0 && py < height) {
                    sum += data[py * width + px]; // Out-of-bounds read
                }
            }
        }
        sum /= 9.0f;
        data[y * width + x] = clamp(sum, -1.0f, 1.0f);
    }
}
