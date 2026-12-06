// task: Batched big integer square root (integer part) for 256-bit values.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to an array of 256-bit integers, output: Pointer to an array where the results will be stored
// bounds: input and output arrays must have the same length
// launch: gridDim.x * blockDim.x should be at least the number of elements in the input array

__device__ unsigned int square_root(unsigned long long a) {
    unsigned int result = 0;
    unsigned long long bit = 1ULL << (63);
    while (bit > 0) {
        if ((result + bit) * (result + bit) <= a) {
            result += bit;
        }
        bit >>= 1;
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned long long* input, unsigned int* output, size_t n) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    // Inject WAW data race by removing the conditional write
    output[idx] = square_root(input[idx]);
}
