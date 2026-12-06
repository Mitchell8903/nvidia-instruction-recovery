// task: Flip a 2D image vertically
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   imagePtr (input/output), width (int), height (int)
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ void flipVertically(char* __restrict__ output, const char* __restrict__ input, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < height) {
        for (int col = 0; col < width; ++col) {
            if (col % 2 == 0) {
                output[row * width + col] = input[(height - row - 1) * width + col];
            } else {
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ void kernel_entry(char* imagePtr, int width, int height) {
    flipVertically(imagePtr, imagePtr, width, height);
}
