// task: Hash table (int key, int val) with a fixed-size __constant__ memory hash function parameter table
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys(int*): Input keys array, values(int*): Output values array, num_keys(int): Number of keys to process
// bounds: num_keys >= 0
// launch: grid-stride loop over all keys

extern "C" __global__ void kernel_entry(int* keys, int* values, const int* hash_table, int num_keys) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_keys) {
        int key = keys[idx];
        int value = hash_table[key % 256]; // Example hash function
        __syncthreads(); // Move this line up to create the race condition
        values[idx] = value;
    }
}
