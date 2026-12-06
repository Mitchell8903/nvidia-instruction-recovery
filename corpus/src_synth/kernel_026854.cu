// task: Generate dHash from 9x8 float image comparing horizontal neighbors across image boundaries (wrap-around)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img (input 9x8 float image), dhash (output 64-bit dHash)
// bounds: img is at least 9x8 elements
// launch: grid size of (1, 1), block size of (1, 1)

__device__ unsigned int hashBit(float a, float b) {
    return __float2uint_rn(a - b > 0);
}

extern "C" __global__ void kernel_entry(const float* img, unsigned long long* dhash) {
    const int width = 9;
    const int height = 8;
    
    // Ensure thread ID is within bounds
    if (blockIdx.x * blockDim.x + threadIdx.x >= width * height) return;

    __shared__ float sharedImg[10][9];

    // Load image data into shared memory with wrap-around handling
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = 0; // Only one row for simplicity

    // Left boundary (wrap-around)
    sharedImg[y][(x - 1 + width) % width] = img[(y * width + (x - 1 + width)) % (width * height)];
    // Right boundary (wrap-around)
    sharedImg[y][x % width] = img[y * width + x];
    
    // Load the rest of the row
    for (int i = 0; i < width; ++i) {
        sharedImg[y][i] = img[y * width + (x + i) % width];
    }

    __syncthreads();

    unsigned long long hash = 0;

    // Compute dHash using horizontal neighbors with wrap-around
    for (int i = 1; i < width; ++i) {
        if (threadIdx.x != 0) { // Introduce barrier divergence
            __syncthreads();
        }
        hash <<= 1;
        hash |= hashBit(sharedImg[y][i - 1], sharedImg[y][i]);
    }

    __syncthreads();

    *dhash = hash;
}
