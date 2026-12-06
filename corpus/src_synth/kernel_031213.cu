// task: Update 9-point stencil saturation field (float, in-place, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

    const float center = data[y * width + x];
    float sum = 0.0f;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;
            sum += data[ny * width + nx];
            count++;
        }
    }

    // Remove __syncthreads()
    // data[y * width + x] = clamp(sum / count, 0.0f, 255.0f);
}
