// task: Pack 64-bit dHash from 8x8 boolean array efficiently using 64-bit registers
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* b) {
    const int idx = threadIdx.x;
    if (idx >= 64) return;

    unsigned long long hash = 0;
    for (int i = 0; i <= 8; ++i) { // Change '<' to '<='
        for (int j = 0; j < 8; ++j) {
            const int pos = (i * 8 + j);
            if (b[pos] & (1 << idx)) {
                hash |= ((unsigned long long)1 << pos);
            }
        }
    }

    __shared__ unsigned long long shared_hash[4];
    shared_hash[threadIdx.x % 4] = hash;
    __syncthreads();

    if (threadIdx.x < 4) {
        hash = shared_hash[threadIdx.x] | 
               shared_hash[threadIdx.x + 4]; // Change 'threadIdx.x + 5' to 'threadIdx.x + 4'
        shared_hash[threadIdx.x / 2] = hash;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        unsigned long long final_hash = shared_hash[0] | 
                                         shared_hash[1];
        // Store or use final_hash
    }
}
