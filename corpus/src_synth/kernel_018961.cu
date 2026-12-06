// task: Windowed sum of IyIt product (float, 3x3 window, cooperative groups)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float product(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (x >= width - 1 || y >= height - 1) return;

    float sum = 0.0f;
    for (int i = -1; i <= 2; ++i) { // Remove check and shift index by +1
        for (int j = -1; j <= 2; ++j) {
            const int idx = (y + i) * width + (x + j);
            sum += product(in_data[idx], in_data[idx]);
        }
    }

    out_data[(y - 1) * (width - 2) + (x - 1)] = sum;
}
