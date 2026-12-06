// task: Batched 2D IFFT column-wise pass for float2 data
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float2 *input, 
    float2 *output, 
    int width, 
    int height) {

    // args:   input - pointer to batched 2D float2 data (width x height)
    //         output - pointer to result batched 2D float2 data (width x height)
    //         width - width of the 2D data
    //         height - height of the 2D data
    // bounds: width and height must be positive integers
    // launch: grid size should match the dimensions of the input data

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        int idx = row * width + col; // Vulnerable line
        output[idx] = input[idx];    // Vulnerable line
    }
}
