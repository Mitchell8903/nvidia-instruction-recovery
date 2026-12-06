// task: Lock-free linear probing hash table (int key, int val) with concurrent lookups only
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys_in: input array of keys, vals_in: input array of values, size_in: number of elements in the input arrays, results_out: output array to store the results
// bounds: keys_in and vals_in must have at least size_in elements each, results_out must have at least size_in elements
// launch: grid stride loop, one thread per element

__device__ int hash_function(int key, int table_size) {
    return key % table_size;
}

extern "C" __global__ void kernel_entry(const int* keys_in, const int* vals_in, const int* sizes_in, int* results_out, int table_size, int num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= num_elements) return;

    int key = keys_in[index];
    int val = vals_in[index];
    int hash = hash_function(key, table_size);
    int probe_step = 1;

    while (true) {
        __syncthreads();
        if (results_out[hash] == -1) {
            results_out[hash] = val;
            break;
        } else if (results_out[hash] == key) {
            results_out[hash] = val;
            break;
        }
        hash = (hash + probe_step) % table_size;
        probe_step += 2;
    }
}
