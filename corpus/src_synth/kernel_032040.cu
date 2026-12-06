// task: Perform a block-wise reduction to find the total number of vehicles (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to array of integers representing vehicle counts per block
// bounds: input size must be a power of 2
// launch: grid size is ceil(numBlocks/256), block size is min(1024, numBlocks)
extern "C" __global__ void kernel_entry(const int* input, int* output) {
    extern __shared__ int shared[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    shared[threadIdx.x] = 0;
    if (idx < gridDim.x) {
        shared[threadIdx.x] = input[idx];
    }
    __syncthreads();

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x / blockDim.x] = shared[0];
    }
}
