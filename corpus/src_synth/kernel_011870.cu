// task: Multi-threaded block-local hash table (int key, int val) using cooperative_groups::thread_block and shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <cooperative_groups.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* hashes, int num_keys) {
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    __shared__ int shared_keys[256];
    __shared__ int shared_vals[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int grid_size = blockDim.x * gridDim.x;

    for (int i = tid; i < num_keys; i += grid_size) {
        int key = keys[i];
        int hash = key % 256; // Simple hash function

        if (hash >= 0 && hash < 256) {
            shared_keys[hash] = key; // WAW race here
            shared_vals[hash] = vals[i]; // WAW race here
        }

        __syncthreads();

        for (int j = 0; j <= hash; ++j) {
            if (shared_keys[j] == key) {
                hashes[i] = shared_vals[j];
                break;
            }
        }

        __syncthreads();
    }
}
