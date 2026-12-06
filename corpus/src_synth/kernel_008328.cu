// task: Directional filter (e.g., 45-degree edge) `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float directional_filter(float* in, int width, int height, int x, int y) {
    float sum = 0.0f;
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        sum += in[(y - 1) * width + (x - 1)] * (-2.0f);
        sum += in[(y - 1) * width + x] * (-1.0f);
        sum += in[(y - 1) * width + (x + 1)] * (0.0f);
        sum += in[y * width + (x - 1)] * (1.0f);
        sum += in[y * width + x] * (2.0f);
        sum += in[y * width + (x + 1)] * (1.0f);
        sum += in[(y + 1) * width + (x - 1)] * (0.0f);
        sum += in[(y + 1) * width + x] * (-1.0f);
        sum += in[(y + 1) * width + (x + 1)] * (-2.0f);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        out[y * width + x] = directional_filter(in, width, height, x, y);
    }
}
