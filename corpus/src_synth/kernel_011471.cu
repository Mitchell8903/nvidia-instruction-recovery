// task: Batched count of non-zero elements in multiple 1D float arrays
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Pointer to the device array of float arrays
// bounds: Each float array has a length of at least 'length'
// launch: grid.x = number of float arrays, block.x = length / 32 + (length % 32 != 0)
extern "C" __global__ void kernel_entry(float* input, int length) {
    extern __shared__ int count[];

    unsigned int idx = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int stride = blockDim.x * gridDim.x;

    if (idx >= length) return; // Change to `if (idx <= length)` to introduce out-of-bounds write

    count[threadIdx.x] = 0;

    for (; idx < length; idx += stride) {
        if (input[idx] != 0.0f) {
            count[threadIdx.x]++;
        }
    }

    __syncthreads();

    int temp[32];
    unsigned int offset = blockDim.x / 2;
    while (offset > 0) {
        if (threadIdx.x < offset) {
            temp[threadIdx.x] = count[threadIdx.x + offset];
        }
        __syncthreads();
        if (threadIdx.x < offset) {
            count[threadIdx.x] += temp[threadIdx.x];
        }
        __syncthreads();
        offset >>= 1;
    }

    if (threadIdx.x == 0) {
        int total = count[0];
        atomicAdd((int*)input + blockIdx.x * length, total);
    }
}
