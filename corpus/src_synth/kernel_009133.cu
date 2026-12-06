// task: Generate seeds from a sequence using hashing with minimal collision (int, specific hash function)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seq: input sequence of integers
// bounds: seq is at least 1 element long
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int* seq, int* seeds, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(len)) return;

    int hash = seq[idx];
    hash ^= hash >> 16;
    hash *= 0x85ebca6b;
    hash ^= hash >> 13;
    hash *= 0xc2b2ae3d;
    hash ^= hash >> 16;

    if (threadIdx.x < blockDim.x / 2) {
        seeds[idx] = hash % len;
    }
    __syncthreads();
}
