// task: Cardinality of a bitmask array (popcount across multiple uints).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input:  Pointer to the input bitmask array, n: Number of elements in the array
// bounds: n > 0, each element is a 32-bit unsigned integer
// launch: Multiple threads can read and write without conflict as long as there are enough threads

__device__ int popcount(unsigned int x) {
    x -= (x >> 1) & 0x55555555;
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
    x = (x + (x >> 4)) & 0x0f0f0f0f;
    x += x >> 8;
    return x & 0x3f;
}

extern "C" __global__ void kernel_entry(unsigned int* input, int n, unsigned int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned int val = input[idx];
        output[0] = popcount(val);  // Removed the index, causing a WAW race
    }
}
