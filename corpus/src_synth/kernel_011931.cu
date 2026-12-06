// task: Hash table (int key, int val) for counting unique pairs of integers (int2 key)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* hash_table_ptr, const int2* keys_ptr, const int* vals_ptr, int num_pairs, int table_size) {
    int pair_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_index >= num_pairs) return;

    const int2& key = keys_ptr[pair_index];
    int val = vals_ptr[pair_index];

    long long hash_key = ((long long)(key.x * 29971) ^ (key.y * 35863)) % table_size;
    if (hash_key < 0) hash_key += table_size; // Ensure non-negative

    int original_val = hash_table_ptr[hash_key]; // Remove atomicAdd
    __syncthreads();

    if (original_val == 0) {
        hash_table_ptr[hash_key] = val; // Plain non-atomic write instead of atomicAdd
    }
}
