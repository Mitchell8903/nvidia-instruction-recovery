// task: Perform 1D IFFT for double2 on GPU using unified memory for zero-copy access
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to input data, output_data: pointer to output data, length: size of the array
// bounds: input_data and output_data must be valid pointers, length must be a power of 2
// launch: gridDim.x * blockDim.x must be at least twice the length

extern "C" __global__ void kernel_entry(double2* input_data, double2* output_data, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= length) {  // Remove bounds guard
        output_data[idx] = input_data[idx];  // Shift read index by -1
    }
}
