// task: Perform bit-reversal permutation on indices (int, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src - input array of integers
// bounds: src size is a power of 2
// launch: gridDim.x * blockDim.x = src size
extern "C" __global__ void kernel_entry(int* src) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockDim.x << 1; // n = 2 * blockDim.x

    for (int s = n >> 1; s > 0; s >>= 1) {
        __syncthreads();
        int j = idx ^ s;
        if (j > idx) {
            int temp = src[idx];
            src[idx] = src[j];
            src[j] = temp;
        }
    }
}
