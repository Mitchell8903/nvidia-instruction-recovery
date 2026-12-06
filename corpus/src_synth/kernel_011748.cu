// task: Double hashing batched insert (int keys, int vals) with global atomics
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys_in, int* vals_in, int* keys_out, int* vals_out, int num_keys, int* hash_table_keys, int* hash_table_vals) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;

    const int key = keys_in[idx];
    const int val = vals_in[idx];

    int bucket1 = key % 1024;
    int bucket2 = (key / 1024) % 1024;

    __shared__ int shared_hash_table_keys[1024 * 2];
    __shared__ int shared_hash_table_vals[1024 * 2];

    if (threadIdx.x < 1024) {
        shared_hash_table_keys[threadIdx.x] = hash_table_keys[threadIdx.x + bucket1 * 1024];
        shared_hash_table_vals[threadIdx.x] = hash_table_vals[threadIdx.x + bucket1 * 1024];
        shared_hash_table_keys[1024 + threadIdx.x] = hash_table_keys[threadIdx.x + bucket2 * 1024];
        shared_hash_table_vals[1024 + threadIdx.x] = hash_table_vals[threadIdx.x + bucket2 * 1024];
    }
    
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    int insert_pos1 = -1;
    for (int i = 0; i < 1024; ++i) {
        if (shared_hash_table_keys[i] == key) {
            shared_hash_table_vals[i] = val;
            return;
        } else if (shared_hash_table_keys[i] == -1 && insert_pos1 == -1) {
            insert_pos1 = i;
        }
    }

    int insert_pos2 = -1;
    for (int i = 0; i < 1024; ++i) {
        if (shared_hash_table_keys[1024 + i] == key) {
            shared_hash_table_vals[1024 + i] = val;
            return;
        } else if (shared_hash_table_keys[1024 + i] == -1 && insert_pos2 == -1) {
            insert_pos2 = 1024 + i;
        }
    }

    int final_insert_pos = insert_pos1 != -1 ? insert_pos1 : insert_pos2;

    if (final_insert_pos != -1) {
        atomicExch(&hash_table_keys[final_insert_pos], key);
        atomicExch(&hash_table_vals[final_insert_pos], val);
    }
}
