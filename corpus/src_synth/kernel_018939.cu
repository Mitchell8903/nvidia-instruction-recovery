// task: Windowed sum of Iy_squared (float, 3x3 window)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float windowed_sum(float* __restrict__ data, int width, int x, int y) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < width) {
                sum += data[ny * width + nx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* __restrict__ input, float* __restrict__ output, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * width) return;

    int x = idx % width;
    int y = idx / width;

    // Injected raw data race: missing __syncthreads()
    float sum = windowed_sum(input, width, x, y);
    output[idx] = sum;  // Race condition here
}
