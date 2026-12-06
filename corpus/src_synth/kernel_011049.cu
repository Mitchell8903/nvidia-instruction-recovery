// task: Filter int8 column by bitmask (val & M == M).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input column of int8 values
//        mask: bitmask to filter against
// bounds: data is a valid pointer; data + gridDim.x * blockDim.x does not overflow
// launch: (gridDim.x * blockDim.x) >= number_of_elements_in_data

extern "C" __global__ void kernel_entry(char* data, char mask) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        char val = data[idx];
        data[idx] = 0; // Example: zero out matching values
        if ((val & mask) == mask) {
            // This read is now unsafe due to missing __syncthreads()
            // Perform the desired action here
        }
    }
}
