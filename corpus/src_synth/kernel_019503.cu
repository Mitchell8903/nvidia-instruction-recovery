// task: Compute SIFT descriptor vector (float) using block-level shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   imgData: input image data, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* imgData, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Shared memory for block-level processing
    __shared__ float sharedImg[16][16];

    // Load data into shared memory with bounds checking
    if (x < width && y < height) {
        const int idx = y * width + x;
        sharedImg[threadIdx.y][threadIdx.x] = imgData[idx];
    }
    __syncthreads();

    // Example operation using shared memory (e.g., computing a local mean)
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (threadIdx.y + i >= 0 && threadIdx.y + i < 16 && threadIdx.x + j >= 0 && threadIdx.x + j < 16) {
                sum += sharedImg[threadIdx.y + i][threadIdx.x + j];
            }
        }
    }

    // Store result back to global memory
    if (x < width && y < height) {
        const int idx = y * width + x;
        imgData[idx] = sum;  // Original line

        // Introducing out-of-bounds write vulnerability
        imgData[idx + 1] = sum;  // Write one past the allocated range
    }
}
