// task: Apply a simple regex match to a char array column, returning boolean.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_char_array: pointer to input character array
// bounds: input_char_array is null-terminated and of size at least gridDim.x * blockDim.x
// launch: 1D block, any grid size
extern "C" __global__ void kernel_entry(char* input_char_array) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    char ch = input_char_array[idx];

    // Simple regex match for lowercase letter 'a'
    bool matches = (ch >= 'a' && ch <= 'z');

    // Remove __syncthreads() to introduce WAR race
    // __syncthreads();

    // Store result back to global memory
    input_char_array[idx] = matches ? '1' : '0';
}
