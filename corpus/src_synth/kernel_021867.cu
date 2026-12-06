// task: Compress int8 binary population by removing identical individuals.
// injection_type: safe

#include <cuda_runtime.h>

// args:   char *input  - Input binary population data
//         char *output - Output compressed binary population data
// bounds: input and output must be valid pointers
// launch: grid stride loop, each thread processes one individual

extern "C" __global__ void kernel_entry(char *input, char *output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int input_size = gridDim.x * blockDim.x;

    // Bounds check for reading from input
    if (tid < input_size) {
        char value = input[tid];
        bool is_unique = true;

        // Check for uniqueness by comparing with all other individuals
        for (int i = 0; i < input_size; ++i) {
            if (input[i] == value && i != tid) {
                is_unique = false;
                break;
            }
        }

        // Write to output if unique
        if (is_unique) {
            int output_index = atomicAdd((int*)&output[0], 1);
            if (output_index < input_size) {
                output[output_index] = value;
            }
        }
    }
}
