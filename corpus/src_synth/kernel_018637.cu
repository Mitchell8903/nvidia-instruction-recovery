// task: First pass of two-pass CCL: assign preliminary labels and record equivalences
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data(char*): Input data array
// bounds: input_size(int): Size of the input data array
// launch: (input_size + block_size - 1) / block_size blocks, any threads per block

__device__ void assign_label(char *input_data, int index, char label) {
    input_data[index] = label; // Removed if condition to introduce WAW race
}

__device__ void record_equivalence(char *equivalences, int index1, int index2) {
    equivalences[index1] = index2; // Removed if condition to introduce WAW race
}

extern "C" __global__ void kernel_entry(char *input_data, char *equivalences, int input_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < input_size) {
        char label = input_data[idx];
        assign_label(input_data, idx, label); // Non-atomic write

        // Simulate recording equivalences
        for (int i = idx - 1; i >= 0; --i) {
            record_equivalence(equivalences, idx, i); // Non-atomic write
        }
    }

    __syncthreads();
}
