// task: Identify alternative suppliers (int, attribute matching, hash table lookup).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input data array
//         attributes - attributes of the data
//         hash_table - precomputed hash table
// bounds: data size <= 1024, attributes size == data size, hash table size >= max(data)
// launch: gridDim.x * blockDim.x should be >= max(data)

extern "C" __global__ void kernel_entry(int* data, int* attributes, int* hash_table) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 1024) {
        int attribute = attributes[idx];
        int bucket = hash_table[attribute];

        // Simulate alternative supplier lookup
        for (int i = 0; i < 32; ++i) { // Assuming max alternative suppliers is 32
            if (hash_table[bucket + i] == data[idx]) {
                // Process the alternative supplier
                // ...
                break;
            }
        }

        // Removed __syncthreads()
    }
}
