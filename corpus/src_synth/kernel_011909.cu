// task: Hash table (int key, int val) with prefetching of next probe locations
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys (input int array), vals (input int array), out (output int array)
// bounds: 0 <= i < N, where N is the number of elements in keys and vals
// launch: at least 1 block with enough threads to cover all N elements

__device__ int hash_function(int key, int table_size) {
    return key % table_size;
}

extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int* out, int table_size, int num_elements) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_elements) return;

    int key = keys[tid];
    int val = vals[tid];

    int index = hash_function(key, table_size);
    while (__ldg(&out[index]) != -1) {  // Prefetch next probe location
        index = (index + 1) % table_size;
    }
    __syncthreads();  // Ensure all threads have prefetched

    out[index] = val;
}
