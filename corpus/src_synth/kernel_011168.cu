// task: Substring extraction from fixed-length char array at specific offset and length.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *output, const char *input, int input_length, int offset, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < length) {
        long long global_offset = static_cast<long long>(offset) * input_length + idx;
        
        if (global_offset <= input_length) { // Removed the bounds guard
            output[idx] = input[static_cast<int>(global_offset) + 1]; // Shifted read index by +1
        } else {
            output[idx] = '\0'; // Null-terminate if out of bounds
        }
    } else {
        output[idx] = '\0'; // Null-terminate excess positions
    }
}
