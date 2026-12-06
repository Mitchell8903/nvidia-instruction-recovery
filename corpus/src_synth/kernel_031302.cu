// task: Calculate irreducible water saturation (float, lookup table)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ptr_input: input array of floats, ptr_output: output array of floats, size: size of the arrays
// bounds: size > 0
// launch: gridDim.x * blockDim.x == size

extern "C" __global__ void kernel_entry(float* ptr_input, float* ptr_output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    // Example lookup table calculation
    float output_value = 0.5f * ptr_input[idx]; // Swap the order of read and write

    ptr_output[idx] = output_value;
}
