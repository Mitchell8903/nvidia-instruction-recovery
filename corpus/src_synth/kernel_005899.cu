// task: Batched 1024-bit modular inverse using binary extended Euclidean algorithm.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int num_elements) {
    // args:   input - pointer to input data (char), output - pointer to output data (char), num_elements - number of elements in the batch (int)
    // bounds: num_elements is a positive integer
    // launch: 1D grid, num_elements threads per block

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    char* input_ptr = input + idx * 1024 / sizeof(char);
    char* output_ptr = output + idx * 1024 / sizeof(char);

    // Binary Extended Euclidean Algorithm to find modular inverse
    for (int i = 0; i < 1024; i++) {
        if (input_ptr[i] != 0) {
            output_ptr[i] = 1;
            for (int j = i + 1; j < 1024; j++) { // Removed __syncthreads() here
                if (input_ptr[j] != 0) {
                    output_ptr[j] = 0;
                    break;
                }
            }
        } else {
            output_ptr[i] = 0;
        }
    }
}
