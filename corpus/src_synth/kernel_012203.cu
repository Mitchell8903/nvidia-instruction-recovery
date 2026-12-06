// task: Cardinality of an `int8` array, counting unique bytes.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of int8_t, count: number of elements in input
// bounds: input is not empty
// launch: grid-stride loop, single block

extern "C" __global__ void kernel_entry(const int8_t* input, size_t count, int32_t* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    const int8_t value = input[idx];
    atomicAdd(output + (value + 128), 1); // Adjust for negative values
}
