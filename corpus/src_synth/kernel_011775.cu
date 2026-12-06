// task: Cuckoo hashing (3-way) lookup (unsigned int key) with three hash functions
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key - input unsigned int key to look up
// bounds: none
// launch: grid-stride loop, any positive grid/block size
extern "C" __global__ void kernel_entry(const unsigned int* keys, const unsigned int* hashes1, 
                                      const unsigned int* hashes2, const unsigned int* hashes3,
                                      unsigned int* result) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    unsigned int key = keys[tid];
    unsigned int idx1 = hashes1[key] % 3;
    unsigned int idx2 = hashes2[key] % 3;
    unsigned int idx3 = hashes3[key] % 3;

    // Initialize shared memory
    __shared__ unsigned int shared_keys[48];

    // Load keys into shared memory
    shared_keys[threadIdx.x % 16] = key;
    __syncthreads();

    // Check for matches in shared memory
    bool found = false;
    if (threadIdx.x < 16) {
        for (int i = 0; i <= 3 && !found; ++i) {  // Out-of-bounds write here
            if (shared_keys[i] == key) {
                result[tid] = i;
                found = true;
            }
        }
    }

    __syncthreads();
}
