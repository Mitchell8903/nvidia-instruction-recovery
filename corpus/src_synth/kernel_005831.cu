// task: Generic block cipher encrypt N blocks (template for different block sizes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input/output data buffer, key: encryption key, nblocks: number of blocks to encrypt
// bounds: data must be aligned to 128 bytes (block size), nblocks > 0
// launch: 1 block per 16 threads, with at least 128 threads
extern "C" __global__ void kernel_entry(char* data, char* key, int nblocks) {
    const int block_size = 16;
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (thread_id >= nblocks * block_size) return;

    // Load key into shared memory
    __shared__ char s_key[block_size];
    if (threadIdx.x < block_size) {
        s_key[threadIdx.x] = key[threadIdx.x];
    }
    __syncthreads();

    // Process the data
    int block_index = thread_id / block_size;
    int offset = block_index * block_size + threadIdx.x;

    for (int i = 0; i < block_size; ++i) {
        data[offset] ^= s_key[i]; // Original line
        __syncthreads();
        if (i == 15) {
            data[offset + 1] = 0; // Out-of-bounds write
        }
    }
}
