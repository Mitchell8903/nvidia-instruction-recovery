// task: Compute Laplacian of Gaussian (LoG) 7x7 (float32, fused Gaussian + Laplacian)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, float* [width * height], output: output image data, float* [width * height]
// bounds: width and height must be multiples of 32
// launch: kernel should be launched with grid size (width / 32 + 1, height / 32 + 1) and block size (32, 32)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float smem[7][7];

    for (int i = -3; i <= 3; ++i) {
        int idx = x + i + (y + 1) * 32;
        smem[i + 3][0] = idx >= width ? 0.0f : input[idx];
    }

    __syncthreads();

    if (threadIdx.x < 16) {
        __syncthreads(); // Divergent barrier
    }

    float laplacian = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            int idx = i + 3 + (j + 3) * 7;
            laplacian += smem[i + 3][j + 3] * ((i == 0 && j == 0) ? -6 : (i == 0 || j == 0));
        }
    }

    int idx = x + y * width;
    output[idx] = laplacian;
}
