// task: Perform bit-flip mutation for int8 binary population (bit-level).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pop - input/output 1D array of int8_t population, size - number of elements in population
// bounds: size > 0
// launch: grid-stride loop

__device__ void flip_bit(int8_t &value) {
    value = ~value;
}

extern "C" __global__ void kernel_entry(int8_t *pop, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= size) {  // Out-of-bounds write introduced here
        flip_bit(pop[idx]);
    }
}
