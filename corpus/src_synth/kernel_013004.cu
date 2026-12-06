// task: Convert 2D matrix to 3D tensor (unflatten) for float
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int rows, 
    int cols, 
    int depth)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    int row = idx / cols;
    int col = idx % cols;

    for (int d = 0; d < depth; ++d) {
        output[(row * cols * depth) + (col * depth) + d] = input[row * cols + col]; // oob_write
    }
}
