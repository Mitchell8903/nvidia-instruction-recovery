// task: Extract contours from a 2D binary image (marching squares, int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: 2D binary image (int), width: grid width, height: grid height, output: contour points (int)
// bounds: input dimensions must be positive and within grid limits, output must have enough space to store all contour points
// launch: gridDim.x * blockDim.x should be at least width, gridDim.y * blockDim.y should be at least height

extern "C" __global__ void kernel_entry(int* input, int width, int height, int* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int index = y * width + x;
    int value = input[index];

    // Simple edge case for contour extraction
    if (value == 1 && 
        ((x > 0 && input[index - 1] == 0) ||
         (x < width && input[index + 1] == 0) ||  // Out-of-bounds read here: x < width - 1 should be x < width
         (y > 0 && input[index - width] == 0) ||
         (y < height - 1 && input[index + width] == 0))) {
        output[atomicAdd((int*)&output[2], 1)] = index;
    }
}
