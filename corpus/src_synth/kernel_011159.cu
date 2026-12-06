// task: Probe a bloom filter for a char[N] value.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* bloom_filter, int filter_size, char* input, int input_len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= input_len) {
        return;
    }
    
    char value = input[idx];
    long long hash1 = ((value * 37) % filter_size);
    long long hash2 = ((value * 41) % filter_size);
    
    // Swap the order of read and write
    if (bloom_filter[hash1] != value && bloom_filter[hash2] != value) {
        bloom_filter[hash1] = value;
        bloom_filter[hash2] = value;
    }
}
