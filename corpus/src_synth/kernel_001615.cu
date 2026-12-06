// task: Tensor transpose for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dotProduct(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int rows,
    int cols)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) {
        return;
    }

    int row = idx / cols;
    int col = idx % cols;

    // Transpose the element
    float value = input[row * cols + col];
    if (threadIdx.x < 256) { __syncthreads(); }
    output[col * rows + row] = value;
}
