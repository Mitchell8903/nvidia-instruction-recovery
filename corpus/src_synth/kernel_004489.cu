// task: Counting sort stable for int arrays (range 0-511)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input array, output: pointer to output array, size: size of the array
// bounds: size must be non-negative, input and output arrays must have at least 'size' elements
// launch: grid-stride loop; block size does not affect correctness

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < size) {
        const int value = input[tid];
        if (value >= 0 && value <= 511) {
            atomicAdd(&output[value], 1);
        } else {
            atomicAdd(&output[value + 1], 1); // Out-of-bounds read
        }
    }
}
