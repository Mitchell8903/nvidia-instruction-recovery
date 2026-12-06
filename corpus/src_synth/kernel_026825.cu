// task: Pack 64-bit aHash from 8x8 boolean array using __brev instruction for reversed bit order
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bits: 8x8 boolean array to pack into a hash
// bounds: bits must be an 8x8 bool array, values are ignored beyond 1
// launch: grid stride loop with block size of at least 64 threads

__device__ unsigned long long pack_hash(bool* bits) {
    unsigned long long hash = 0;
    for (int i = 0; i < 64; ++i) {
        if (bits[i]) {
            hash |= 1ULL << i;
        }
    }
    return __brev(hash);
}

extern "C" __global__ void kernel_entry(bool* bits, unsigned long long* hashes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        hashes[idx] = pack_hash(&bits[idx * 8]);
    }
}
