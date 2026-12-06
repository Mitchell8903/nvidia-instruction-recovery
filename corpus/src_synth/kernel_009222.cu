// task: Generate unique k-mers from multiple sequences using atomic inserts.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seqs - pointer to an array of char arrays representing DNA sequences
// bounds: seqs must be a valid pointer, each sequence is null-terminated, max length 128
// launch: grid-stride loop with block size (32, 32, 1), global stride should match block size

extern "C" __global__ void kernel_entry(char **seqs, int *k_mers, int num_seqs, int k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_seqs * 128) return;

    const char *seq = seqs[idx / 128];
    int offset = idx % 128;
    if (offset + k > 128) return;

    unsigned int hash = 0;
    for (int i = 0; i < k; ++i) {
        hash = hash * 4 + seq[offset + i] - 'A';
    }

    // WAW data race vulnerability introduced here
    k_mers[hash] = 1; // Removed atomicAdd and replaced with plain write
}
