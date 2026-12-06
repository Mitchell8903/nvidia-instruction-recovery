// task: Batch K-mer hashing for `int8` packed sequences using warp shuffle.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* __restrict__ sequences, int* __restrict__ hashes, int sequence_count, int kmer_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    if (bid >= sequence_count) return;

    const char* seq = sequences + bid * 4; // Each 4 bytes contain 4 packed characters
    int hash = 0;

    for (int i = 0; i < kmer_size; ++i) {
        const int idx = tid * kmer_size + i;
        if (idx >= sequence_count * 4) break; // Bounds check

        hash ^= __shfl_xor_sync(0xFFFFFFFF, seq[idx / 4], idx % 4); // Mix K-mer
    }

    hashes[bid] = hash; // Remove atomicAdd to introduce WAW race
}
