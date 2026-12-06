// task: AES-256 CTR mode decryption N blocks (with `atomicCAS` for counter synchronization)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input AES blocks, out_data - output plaintext, counter - shared counter, step - increment for counter, num_blocks - number of blocks to decrypt
// bounds: in_data and out_data must be at least num_blocks * block_size bytes large. counter must be a pointer to a long long.
// launch: Each thread should handle one AES block.

extern "C" __global__ void kernel_entry(char* in_data, char* out_data, unsigned long long* counter, int step, int num_blocks) {
    const int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx < num_blocks) {
        atomicAdd(counter, step); // Removed __syncthreads()
        unsigned long long local_counter = *counter; // Race condition here
        // AES-256 decryption logic here using the local_counter
        // ...
    }
}
