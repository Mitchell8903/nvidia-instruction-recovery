// task: Perform differential encoding on a 1D array of signed integers (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of signed integers
// bounds: input size is a multiple of blockDim.x and gridDim.x
// launch: gridDim.x * blockDim.x must be >= input size

__device__ int diff_encode(int curr, int prev) {
    return curr - prev;
}

extern "C" __global__ void kernel_entry(const int* input, int* output, const int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx > 0 && idx < size) {
        int prev = input[idx - 1];
        int curr = input[idx];
        output[idx] = diff_encode(curr, prev);
    }
}
