// task: Binarize 8x8 LL subband coefficients based on their standard deviation for 64-bit wHash
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, char* output) {
    __shared__ float shared[64];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 64) return;

    // Load data into shared memory
    shared[idx] = input[idx];
    __syncthreads();

    // Reduce to find the maximum and minimum values in the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] = max(shared[threadIdx.x], shared[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write the result to global memory
    float block_max = shared[0];
    float mean = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        mean += input[blockIdx.x * blockDim.x + i];
    }
    mean /= blockDim.x;

    float stddev = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        float diff = input[blockIdx.x * blockDim.x + i] - mean;
        stddev += diff * diff;
    }
    stddev /= blockDim.x;
    stddev = sqrt(stddev);

    char threshold = block_max > stddev ? 1 : 0;
    output[0] = threshold; // Removed atomicAdd, now a plain write
}
