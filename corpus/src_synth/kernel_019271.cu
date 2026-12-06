// task: Disparity map median filtering (float, 5x5 window, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float median(float a, float b, float c, float d, float e) {
    __shared__ float s[5];
    s[threadIdx.x] = e;
    __syncthreads();

    s[threadIdx.x] = (s[0] + s[1]) * 0.5f; // Average first two
    s[threadIdx.x] = (s[1] + s[2]) * 0.5f; // Average next three
    s[threadIdx.x] = (s[2] + s[3]) * 0.5f; // Average next three
    s[threadIdx.x] = (s[3] + s[4]) * 0.5f; // Average last two

    return s[threadIdx.x];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || x >= width - 2 || y < 2 || y >= height - 2) return; // Edge case

    float values[5];
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            const int idx = (y + j) * width + (x + i);
            values[i + 2] = input[idx];
        }
    }

    output[y * width + x] = median(values[0], values[1], values[2], values[3], values[4]);
    values[5] = 1.0f; // Out-of-bounds write
}
