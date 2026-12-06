// task: Unpack multiple small integers from a single uint (uint input, int8 val1, val2, val3 output)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input - packed uint containing 3 values, each up to 8 bits
// bounds: input is a valid packed uint with values in range [0, 255]
// launch: any valid grid/block size

extern "C" __global__ void kernel_entry(uint* input, int8_t* val1, int8_t* val2, int8_t* val3) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only process one element

    uint packed_val = input[idx];
    *val1 = static_cast<int8_t>((packed_val >> 8) & 0xFF); // Swapped read and write order
    __syncthreads(); // Missing barrier here to separate read from write
    *val2 = static_cast<int8_t>(packed_val & 0xFF);
}
