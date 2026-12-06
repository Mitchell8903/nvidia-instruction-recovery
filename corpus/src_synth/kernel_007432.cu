// task: Perform an in-place matrix transpose for a small dense matrix using shared memory (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    __shared__ float sharedMem[16 * 16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        sharedMem[threadIdx.y * 16 + threadIdx.x] = input[row * cols + col];
    }

    __syncthreads();

    if (col < rows && row < cols) {
        output[col * rows + row] = sharedMem[threadIdx.x * 16 + threadIdx.y];
    }
}
