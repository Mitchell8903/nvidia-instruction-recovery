// task: Raster 3x3 mean filter (float, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long nx = x + i;
            long long ny = y + j;

            if (nx >= width || ny >= height) continue;

            sum += input[ny * width + nx];
            count++;
        }
    }

    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
    output[y * width + x] = sum / count;
}
