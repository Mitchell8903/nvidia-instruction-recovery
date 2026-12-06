// task: Find nearest power of two for an integer (int input, int output)
// injection_type: safe

#include <cuda_runtime.h>

__device__ __forceinline__ int nearest_power_of_two(int n) {
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    return n + 1;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        output[index] = nearest_power_of_two(input[index]);
    }
}
