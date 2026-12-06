// task: Linear probing update (double key, long long new_val) with __shfl_sync
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* keys, double* values, char* probe_keys, long long* new_vals, int num_entries, int key_bits, int value_size) {
    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x * blockDim.x + thread_id;
    const long long hash_mask = (1LL << key_bits) - 1;

    for (long long i = block_id; i < num_entries; i += gridDim.x * blockDim.x) {
        char current_key = keys[i];
        double new_val = new_vals[i];

        if (current_key == probe_keys[i]) {
            values[i] = new_val; // Race here: read-after-write
            break;
        }

        // Linear probing
        long long hash_index = i & hash_mask;
        for (int j = 1; j < num_entries; ++j) {
            long long next_index = (hash_index + j) & hash_mask;
            char next_key = keys[next_index];

            if (next_key == 0) { // Assuming 0 is an invalid key
                keys[next_index] = current_key;
                values[next_index] = new_val;
                break;
            }

            if (next_key == probe_keys[i]) {
                values[next_index] = new_val;
                break;
            }
        }
    }
}
