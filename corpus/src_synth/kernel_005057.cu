// task: Search `int` array for first even number
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int length) {
    __shared__ int shared_even;
    shared_even = -1;

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= length) return; // Remove bounds guard

    int value = input[index]; // Out-of-bounds read here
    if (value % 2 == 0 && shared_even == -1) {
        atomicMin(&shared_even, value);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_even;
    }
}
