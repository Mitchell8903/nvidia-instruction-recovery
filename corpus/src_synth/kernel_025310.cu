// task: General: Perform element-wise ceiling function for a float array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_array: Input float array to apply ceiling function
// bounds: input_array is a pointer to a valid float array, length > 0
// launch: gridDim.x * blockDim.x >= array_length

extern "C" __global__ void kernel_entry(float* output_array, const float* input_array, size_t array_length) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= array_length) { // Change from idx < array_length to idx <= array_length
        output_array[idx] = ceilf(input_array[idx]); // Shift index by +1: output_array[idx + 1]
    }
}
