// task: Filter peptide sequences by minimum length (int, string length check)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input_lengths, char** sequences, int min_length, int* output_mask) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= *input_lengths) return;

    const char* sequence = sequences[global_id];
    int length = 0;
    while (sequence[length] != '\0') {
        length++;
    }

    output_mask[global_id] = 1; // WAW data race: multiple threads write to the same address without coordination
}
