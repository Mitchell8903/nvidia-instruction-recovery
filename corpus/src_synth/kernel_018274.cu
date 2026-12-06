// task: Perform morphological opening 3x3 (uint8, erosion then dilation)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int pitch) {
    
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ unsigned char shared[3][3];

    // Load data into shared memory
    long long idx = y * pitch + x;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (x + j >= 0 && x + j < width && y + i >= 0 && y + i < height) {
                shared[i + 1][j + 1] = input[idx + j];
            } else {
                shared[i + 1][j + 1] = 255; // Boundary condition
            }
        }
    }

    __syncthreads();

    // Erosion
    unsigned char min_val = 255;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (shared[i + 1][j + 1] < min_val) {
                min_val = shared[i + 1][j + 1];
            }
        }
    }

    __syncthreads();

    // Dilation
    unsigned char max_val = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (shared[i + 1][j + 1] > max_val) {
                max_val = shared[i + 1][j + 1];
            }
        }
    }

    __syncthreads();

    // Write result to output
    output[idx + pitch] = max_val; // Out-of-bounds write
}
