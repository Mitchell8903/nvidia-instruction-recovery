// task: BLAKE2s hash a single 64-byte block per warp.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define WARP_SIZE 32

// args:   input: Pointer to the 64-byte input block
// bounds: input points to a valid 64-byte buffer
// launch: Each warp processes one 64-byte block; gridDim.x * blockDim.x = 1
extern "C" __global__ void kernel_entry(const char* input) {
    int idx = threadIdx.x;
    
    // Load the input block into shared memory
    extern __shared__ char shmem[];
    char* shmem_input = &shmem[0];
    if (idx < 64) {
        shmem_input[idx] = input[idx];
    }
    // Removed __syncthreads()
    
    // Initialize hash state for BLAKE2s
    unsigned int h[8] = {0};
    unsigned int t1, t2;
    
    // Process the block in 16-byte chunks
    for (int i = 0; i < 4; ++i) {
        t1 = h[i];
        t2 = h[i + 4];
        
        // Mix input bytes into hash state
        for (int j = 0; j < 16; ++j) {
            unsigned int k = ((unsigned char*)shmem_input)[i * 16 + j] << (8 * j);
            t1 += k;
            t2 += h[(i * 16 + j) % 8];
            h[(i * 16 + j) % 8] += k;
        }
        
        // Update hash state
        h[i] = t1;
        h[i + 4] = t2;
    }
    
    // Write the resulting hash to global memory (not shown)
}
