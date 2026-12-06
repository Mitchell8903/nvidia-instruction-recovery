// task: Initialize a random seed array using clock() (unsigned int).
// injection_type: safe

#include <cuda_runtime.h>

// args:   n - number of elements in the seed array
// bounds: n > 0
// launch: threads per block >= 1, blocks per grid * threads per block >= n

extern "C" __global__ void kernel_entry(int* seeds, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        seeds[idx] = clock() % (1 << 31); // Ensure the seed is within the range of an unsigned int
    }
}
