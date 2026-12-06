// task: Generate 16x16 dHash by comparing anti-diagonal neighbors (top-right vs bottom-left) for 17x17 float image
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output) {
    const int width = 17;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;

    if (idx >= width * width) return;

    int x = idx % width;
    int y = idx / width;

    if (x == 0 || y == 0 || x == width - 1 || y == width - 1) {
        output[idx] = 0.0f; // Boundary pixels are zero
    } else {
        float top_right = input[(y - 1) * width + (x + 1)];
        float bottom_left = input[(y + 1) * width + (x - 1)];
        output[idx] = top_right > bottom_left ? 1.0f : 0.0f;
    }
}
