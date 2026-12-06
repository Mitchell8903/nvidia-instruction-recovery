// task: CT reconstruction, float, metal-induced streak artifact reduction (NMAR method component)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safe_access(float* arr, int w, int h, int x, int y) {
    return (x >= 0 && x < w && y >= 0 && y < h) ? arr[y * w + x] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += safe_access(input_data, width, height, x + i, y + j);
        }
    }

    // Remove __syncthreads() here
    output_data[y * width + x] = sum / 9.0f;
}
