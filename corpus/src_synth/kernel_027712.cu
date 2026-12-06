// task: Quantize prediction residuals for 8x8 block (int16 input, float QP)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input data in int16 format, QP: quantization parameter as int, output: output data in float format
// bounds: input size is a multiple of 8x8 blocks
// launch: gridDim.x * blockDim.x == number of blocks, gridDim.y * blockDim.y == number of rows, gridDim.z * blockDim.z == number of columns

extern "C" __global__ void kernel_entry(int16_t* input, int QP, float* output) {
    const int blockRow = blockIdx.y * blockDim.y + threadIdx.y;
    const int blockCol = blockIdx.x * blockDim.x + threadIdx.x;

    if (blockRow >= blockDim.y || blockCol >= blockDim.x) return;

    __shared__ int16_t sharedInput[8][8];
    __syncthreads();

    // Load data into shared memory
    for (int i = 0; i < 8; ++i) {
        const int inputIdx = (blockRow * blockDim.y + i) * blockDim.x + blockCol;
        if (inputIdx < gridDim.z * blockDim.z) {
            sharedInput[i][threadIdx.x] = input[inputIdx];
        }
    }
    __syncthreads();

    // Quantize the data
    for (int i = 0; i < 8; ++i) {
        const float quantizedValue = static_cast<float>(sharedInput[threadIdx.y][i]) / QP;
        if (threadIdx.x < blockDim.x - 1) { __syncthreads(); } // Divergent barrier
        output[(blockRow * blockDim.y + i) * blockDim.x + blockCol] = quantizedValue;
    }
}
