// task: LSD Radix sort unsigned int key-double value pairs
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys (input array of unsigned int), values (input/output array of doubles), size (number of elements)
// bounds: size > 0, keys and values arrays are at least size elements long
// launch: grid stride loop, block size multiple of warp size

extern "C" __global__ void kernel_entry(unsigned int* keys, double* values, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    // Perform the LSD radix sort
    unsigned int key = keys[tid];
    double value = values[tid];

    // Sorting logic here...

    keys[tid] = key;
    values[tid] = value;
}
