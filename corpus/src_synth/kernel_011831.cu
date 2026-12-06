// task: Chained hash table lookup (int key) with __ldg for node data
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key: int - the key to search in the hash table
// bounds: 0 <= key < 2^31
// launch: grid-stride loop with shared memory for node data

__device__ __forceinline__ bool is_valid_index(int index) {
    return (index >= 0 && index < 2147483647);
}

extern "C" __global__ void kernel_entry(const int* keys, const int* values, int* output, int num_entries) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_entries) return;

    const int key_to_find = keys[tid];
    const int hash_table_size = 2147483647; // 2^31 - 1
    const int base_index = key_to_find % hash_table_size;
    const int stride = blockDim.x * gridDim.x;

    for (int i = 0; i < stride; ++i) {
        const int index = __ldg(&base_index + i);
        if (!is_valid_index(index)) continue;

        // Simulate reading node data with __ldg
        // Replace this with actual data loading code as needed
        const int node_value = __ldg(&values[index]);
        if (node_value != 0) {
            output[tid] = node_value; // Removed __syncthreads()
            return;
        }
    }

    output[tid] = -1; // Not found
}
