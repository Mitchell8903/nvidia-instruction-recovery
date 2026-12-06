// task: Sort `float` array using a parallel distributed radix sort across multiple GPUs (multi-grid)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int size) {
    // args:   d_input - input array of floats to sort; d_output - output sorted array; size - number of elements in the arrays
    // bounds: size is a non-negative integer
    // launch: grid-stride loop, each block sorts a segment of the array

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform radix sort here
    d_output[idx] = d_input[idx];  // WAW data race vulnerability introduced
}
