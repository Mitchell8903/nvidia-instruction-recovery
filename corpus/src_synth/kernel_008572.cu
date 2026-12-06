// task: Unsharp mask filter 5x5 (float, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s[5][5];

    int idx = y * width + x;
    s[threadIdx.y][threadIdx.x] = input[idx];
    __syncthreads();

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float sum = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                sum += s[threadIdx.y + i + 3][threadIdx.x + j + 3]; // Out-of-bounds read here
            }
        }
        float center = s[2][2];
        output[idx] = center + 1.5f * (center - sum / 25.0f);
    } else {
        output[idx] = input[idx];
    }
}
