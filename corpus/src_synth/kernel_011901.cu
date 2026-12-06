// task: Hash table (char* key_hash, int val) using pre-hashed string keys (insert)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key_hash - pre-hashed string keys, val - corresponding values
// bounds: key_hash is a pointer to an array of char* strings, val is a pointer to an array of int
// launch: grid-stride loop over the input arrays

__device__ void insert_into_table(char** key_hash, int* val, char* new_key, int new_val, int table_size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < table_size && key_hash[tid] == nullptr) {
        // Intentionally removed the __syncthreads()
        key_hash[tid] = new_key;  // WAR race: thread A writes before B has read
        val[tid] = new_val;
    }
}

extern "C" __global__ void kernel_entry(char** key_hash, int* val, char* new_key, int new_val, int table_size) {
    insert_into_table(key_hash, val, new_key, new_val, table_size);
}
