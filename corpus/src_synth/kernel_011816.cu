// task: Chained hash table insert (float key, int val) using custom float hash and global lists
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys - pointer to float keys array
//         vals - pointer to int values array
//         n    - number of elements to insert
// bounds: n > 0, keys and vals are valid for n elements
// launch: grid-stride loop, blocks can handle any n

__device__ unsigned int custom_hash(float key, unsigned int table_size) {
    // Example hash function using key's bits
    unsigned int hash = *reinterpret_cast<unsigned int*>(&key);
    return hash % table_size;
}

extern "C" __global__ void kernel_entry(float* keys, int* vals, int n, float* global_lists, int list_size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    unsigned int hash_index = custom_hash(keys[tid], list_size);
    for (int i = 0; i < list_size; ++i) {
        int idx = hash_index + i;
        if (__syncthreads(), global_lists[idx] == -1) { // Assuming -1 is unused
            __syncthreads(); // Missing barrier here
            global_lists[idx] = keys[tid];
            vals[idx] = vals[tid];
            break;
        }
    }
}
