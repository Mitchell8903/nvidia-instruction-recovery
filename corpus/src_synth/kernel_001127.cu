// task: Global sum reduction of a 2D tensor along rows, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input - pointer to the 2D tensor, output - pointer to the result array, rows - number of rows in the tensor, cols - number of columns in the tensor
// bounds: input and output must be valid pointers, rows and cols must be positive integers
// launch: grid size should be (rows+31)/32 x 1, block size should be 32 x 1

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    extern __shared__ float sdata[];

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    if (row < rows && col < cols) {
        sum = input[row * cols + col];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            sum += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    sdata[threadIdx.x] = sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
