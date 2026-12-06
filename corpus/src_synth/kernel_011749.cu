// task: Double hashing batched lookup (int keys) with coalesced reads
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_keys: [input keys to lookup] keys: [size of input keys] hash_table: [hash table data] values: [output values]
// bounds: keys <= 1024 * blockDim.x * gridDim.x, hash_table size is large enough
// launch: [keys] threads per block

__device__ int double_hash(int key, int capacity) {
    return (key % capacity + (key / capacity) % capacity) % capacity;
}

extern "C" __global__ void kernel_entry(int* input_keys, int keys, float* hash_table, float* values) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const long long global_id = static_cast<long long>(bid) * blockDim.x + tid;

    if (global_id < keys) {
        const int key = input_keys[tid];
        const int capacity = static_cast<int>(hash_table[0]);
        int index1 = double_hash(key, capacity);
        int index2 = (index1 + 1) % capacity;
        
        __syncthreads(); // Move the syncthreads here to create a race

        float value1 = hash_table[index1 * sizeof(float)];
        float value2 = hash_table[index2 * sizeof(float)];

        if (value1 != -1.0f && value1 == key) {
            values[tid] = value1;
        } else if (value2 != -1.0f && value2 == key) {
            values[tid] = value2;
        }
    }

    __syncthreads();
}
