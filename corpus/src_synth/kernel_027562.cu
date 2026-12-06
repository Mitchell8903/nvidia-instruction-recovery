// task: IDWT 5/3 lifting scheme for 8x8 block (float, 1 level, to uint8)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    // args:   input (input data), output (output data), width (width of the block)
    // bounds: width must be 8
    // launch: grid size (1, 1), block size (8, 8)

    __shared__ float shared[64];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = idx / 8;
    int col = idx % 8;

    if (col < width) {
        shared[idx] = input[row * width + col];
    }

    __syncthreads();

    // Remove the conditional guard to allow multiple threads to write to the same address
    output[row * width + col] = row * width + col;  // Non-atomic write instead of atomic operation

    __syncthreads();
}
