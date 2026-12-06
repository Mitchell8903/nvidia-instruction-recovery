// task: Extract key-dependent `double` watermark from 16x16 DCT coefficients.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input DCT coefficients (float), output: pointer to output watermark (float)
// bounds: input must be aligned and padded for 16x16 blocks, output buffer size is at least 16 elements
// launch: gridDim.x * blockDim.x should equal the number of 16x16 blocks in the input data

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int blockX = blockIdx.x;
    const int blockY = blockIdx.y;
    const int threadX = threadIdx.x;
    const int threadY = threadIdx.y;

    const long long idx = (blockY * 16 + threadY) * 256 + (blockX * 16 + threadX);

    __shared__ float sharedInput[256];

    sharedInput[threadIdx.y * 16 + threadIdx.x] = input[idx];
    __syncthreads();

    if (threadX < 8 && threadY == 0) {
        double key = 1.732050807568877; // sqrt(3)
        output[blockIdx.y * blockDim.y + blockIdx.x] = sharedInput[0] * key;
    }
}
