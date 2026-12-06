// task: Batch matrix transpose (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int rows,
    int cols) {
    
    // Thread index
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row < rows && col < cols) {
        // Compute element in the transposed matrix
        int input_index = row * cols + col;
        int output_index = col * rows + row;

        // Transpose and write to output with out-of-bounds write vulnerability
        output[output_index + 1] = input[input_index]; // Shifted index by +1
    }
}
