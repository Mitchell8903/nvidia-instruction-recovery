// task: Crop 2D float matrix by removing border elements
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input 2D float matrix, width: Width of the input matrix, height: Height of the input matrix, output: Output 2D float matrix, cropWidth: Width of the border to remove from each side, cropHeight: Height of the border to remove from each side
// bounds: width >= 2*cropWidth && height >= 2*cropHeight
// launch: blockDim.x == 16 && blockDim.y == 16

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output, int cropWidth, int cropHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for global memory access
    if (x < cropWidth || x >= width - cropWidth || y < cropHeight || y >= height - cropHeight) {
        return;
    }

    // Calculate the indices for the output matrix
    int outputX = x - cropWidth + 1; // Out-of-bounds read here
    int outputY = y - cropHeight;

    // Copy the element from input to output
    output[outputY * (width - 2 * cropWidth) + outputX] = input[y * width + x];
}
