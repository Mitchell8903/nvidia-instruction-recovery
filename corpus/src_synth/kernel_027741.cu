// task: Deblocking filter horizontal edges 16x16 (Luma, shared memory, multi-warp)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input luma image data (char*)
// bounds: width and height are multiples of 16
// launch: blockDim.x must be a multiple of warp size

extern "C" __global__ void kernel_entry(char* output, const char* input, int width, int height) {
    extern __shared__ char shared[];
    const int tileWidth = 16;
    const int tileHeight = 16;
    const int x = blockIdx.x * tileWidth + threadIdx.x;
    const int y = blockIdx.y * tileHeight + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Load data into shared memory
    const int inputIdx = y * width + x;
    const int halfTileWidth = tileWidth / 2;
    char topLeft, topCenter, topRight, centerLeft, centerRight, bottomLeft, bottomCenter, bottomRight;
    if (x >= halfTileWidth && x < width - halfTileWidth) {
        topLeft = input[inputIdx - width - 1];
        topCenter = input[inputIdx - width];
        topRight = input[inputIdx - width + 1];
        centerLeft = input[inputIdx - 1];
        centerRight = input[inputIdx + 1];
        bottomLeft = input[inputIdx + width - 1];
        bottomCenter = input[inputIdx + width];
        bottomRight = input[inputIdx + width + 1];
    } else {
        topLeft = topCenter = topRight = centerLeft = centerRight = bottomLeft = bottomCenter = bottomRight = 0;
    }
    shared[threadIdx.y * tileWidth + threadIdx.x] = centerRight - centerLeft; // WAW race here
    __syncthreads();

    // Apply deblocking filter
    char result = 0;
    if (threadIdx.x < halfTileWidth) {
        result = topLeft + shared[threadIdx.y * tileWidth + threadIdx.x + 1];
    } else {
        result = topCenter + shared[threadIdx.y * tileWidth + threadIdx.x - 1];
    }

    // Store output
    output[inputIdx] = result;
}
