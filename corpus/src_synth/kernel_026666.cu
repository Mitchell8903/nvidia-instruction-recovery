// task: Fused dHash: resize 1024x1024 to 9x8, grayscale, calculate vertical differences, binarize, pack (uint8_t, shared memory for resize)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data (unsigned char), width: input image width, height: input image height
// bounds: width and height are multiples of 32, width >= 1024, height >= 1024
// launch: gridDim.x = ceil(width / 32), gridDim.y = ceil(height / 32), blockDim.x = 32, blockDim.y = 32

extern "C" __global__ void kernel_entry(unsigned char* input, unsigned char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ unsigned char shared[32][32];

    // Load input into shared memory
    int idx = y * width + x;
    if (x < 9 && y < 8) {
        shared[threadIdx.y][threadIdx.x] = input[idx];
    }
    __syncthreads();

    // Resize and grayscale
    if (threadIdx.x < 9 && threadIdx.y < 8) {
        int gx = x * width / 1024;
        int gy = y * height / 1024;
        unsigned char pixel = shared[gy][gx];
        output[idx] = (pixel + pixel + pixel) / 3; // Simple average for grayscale
    }
}
