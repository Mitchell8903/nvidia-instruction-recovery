// task: Apply 3x3 Max filter (grayscale dilation) to float image
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float max_val = input[idx];

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + j;
            const int ny = y + i;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                max_val = fmaxf(max_val, input[ny * width + nx]);
            }
        }
    }

    __syncthreads(); // Introduce barrier divergence

    output[idx] = max_val;
}
