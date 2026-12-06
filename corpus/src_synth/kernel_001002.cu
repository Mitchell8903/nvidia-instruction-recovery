// task: Reorder 2D tensor from row-major to column-major, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input tensor, output: pointer to output tensor, width: width of the tensor, height: height of the tensor
// bounds: none
// launch: grid-stride loop, global memory access must be bounds-checked

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        const int input_idx = row * width + col;
        const int output_idx = col * height + row;
        output[output_idx] = input[input_idx]; // Removed __syncthreads()
    }
}
