// task: Simulate horizontal flipping of `int` image.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Calculate the index of the pixel to flip
    int input_idx = y * width + x;
    int output_idx = y * width + (width - 1 - x);

    // Perform the horizontal flip
    output[output_idx] = input[input_idx]; // OOB read here, change to output_idx + 1 to detect
}
