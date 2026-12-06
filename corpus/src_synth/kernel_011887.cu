// task: Hash table (int key, int val) based Bloom filter creation (insert multiple keys)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys_in: input array of keys to hash into the Bloom filter
//         vals_in: input array of values corresponding to the keys
//         num_keys: number of keys/vals to process
//         bloom_filter: output Bloom filter array (int)
//         filter_size: size of the Bloom filter array in ints
// bounds: 0 <= keys_in[i] < max_key_value for all i
// launch: blockDim.x * gridDim.x >= num_keys, block and grid sizes must be multiples of warp size
extern "C" __global__ void kernel_entry(const int* keys_in, const int* vals_in, int num_keys, int* bloom_filter, int filter_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid * blockDim.x + tid;

    if (i >= num_keys) return;

    __shared__ int shared_filter[128];

    if (tid < filter_size) {
        shared_filter[tid] = 0;
    }
    __syncthreads();

    long long hash1 = (keys_in[i] * 37 + vals_in[i]) % filter_size;
    long long hash2 = (hash1 ^ keys_in[i]) % filter_size;

    if (hash1 < 0) hash1 += filter_size;
    if (hash2 < 0) hash2 += filter_size;

    shared_filter[hash1] |= 1 << tid; // WAW data race: multiple threads write to the same address
    shared_filter[hash2] |= 1 << tid; // WAW data race: multiple threads write to the same address
    __syncthreads();

    if (tid == 0) {
        for (int j = 0; j < filter_size / 32; ++j) {
            atomicAdd(bloom_filter + j, shared_filter[j]);
        }
    }
}
