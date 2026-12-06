// task: Calculate Hamming distance (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - first input integer, y - second input integer, result - output pointer for Hamming distance
// bounds: none
// launch: grid-stride loop over all threads
extern "C" __global__ void kernel_entry(int x, int y, int* result) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long a = (unsigned long long)x ^ (unsigned long long)y;
    unsigned int hamming_dist = 0;

    // Count the number of set bits
    while (a != 0) {
        hamming_dist += a & 1;
        a >>= 1;
    }

    // Store the result in global memory
    if (tid == 0) {
        *result = hamming_dist;  // OOB write here: *result instead of *(result + 1)
    }
}
