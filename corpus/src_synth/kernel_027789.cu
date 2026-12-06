// task: Parallel Huffman table generation for entire slice (cooperative groups for reduction)
// injection_type: war_data_race

// args:   input_data, output_table, num_elements, min_value, max_value
// bounds: 0 <= i < num_elements, min_value <= input_data[i] <= max_value
// launch: Grid-stride loop with cooperative groups for reduction

#include <cuda_runtime.h>

__device__ int calculate_frequency(char* input_data, long long start_index, long long end_index) {
    int frequency = 0;
    for (long long i = start_index; i < end_index; i++) {
        if (input_data[i] >= 0 && input_data[i] <= 255) {
            frequency++;
        }
    }
    return frequency;
}

extern "C" __global__ void kernel_entry(char* input_data, int* output_table, int num_elements, char min_value, char max_value) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long start_index = tid * (long long)num_elements / gridDim.x;
    long long end_index = (tid + 1) * (long long)num_elements / gridDim.x;

    // Ensure thread IDs do not exceed array bounds
    if (start_index >= num_elements || end_index > num_elements) {
        return;
    }

    int frequency = calculate_frequency(input_data, start_index, end_index);

    // Perform reduction within a block using cooperative groups
    int temp_freq = frequency;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            temp_freq += __shfl_down_sync(0xFFFFFFFF, temp_freq, s);
        }
        // Missing __syncthreads() here
    }

    // Write the result from thread 0 of each block
    if (threadIdx.x == 0) {
        output_table[blockIdx.x] = temp_freq;
    }
}
