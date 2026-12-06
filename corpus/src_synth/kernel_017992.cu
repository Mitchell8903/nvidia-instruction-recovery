// task: Compute Sobel X gradient (float32, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float sum = 0.0f;

    __shared__ float s[3][3];
    s[threadIdx.y][threadIdx.x] = input[idx];
    __syncthreads();

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        sum += s[y - 1][x - 1] * (-1);
        sum += s[y - 1][x + 0] * (-2);
        sum += s[y - 1][x + 1] * (-1);
        sum += s[y + 0][x - 1] * ( 1); // Out-of-bounds read here
        sum += s[y + 0][x + 0] * ( 0);
        sum += s[y + 0][x + 1] * ( 1);
        sum += s[y + 1][x - 1] * ( 1);
        sum += s[y + 1][x + 0] * ( 2);
        sum += s[y + 1][x + 1] * ( 1);
    }

    output[idx] = sum;
}
