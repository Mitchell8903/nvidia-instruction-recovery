// task: Compute image X-gradient (uint8 input, float output, Sobel 3x3)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned char* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    float gx = 0.0f;
    float gy = 0.0f;

    __shared__ unsigned char shared[3][3];
    shared[threadIdx.y][threadIdx.x] = input[idx];

    if (x > 0) {
        gx += -1.0f * shared[threadIdx.y][threadIdx.x - 1];
    }
    if (x < width - 1) {
        gx += 1.0f * shared[threadIdx.y][threadIdx.x + 1];
    }

    if (y > 0) {
        gy += -1.0f * shared[threadIdx.y - 1][threadIdx.x];
    }
    if (y < height - 1) {
        gy += 1.0f * shared[threadIdx.y + 1][threadIdx.x];
    }

    __syncthreads();

    output[idx] = sqrtf(gx * gx + gy * gy);
}
