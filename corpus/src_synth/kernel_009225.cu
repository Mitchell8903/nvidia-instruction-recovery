// task: K-mer generation from BAM reads, handling CIGAR strings.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* reads,
    const short* cigar,
    int* kmers,
    int read_len,
    int kmer_size,
    int read_count) {

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= read_count) return;

    const char* current_read = reads + tid * read_len;
    const short* current_cigar = cigar + tid * 2;

    for (int i = 0; i <= read_len - kmer_size; ++i) {
        int kmer_index = tid * (read_len - kmer_size + 1) + i;
        kmers[kmer_index] = 0;

        for (int j = 0; j < kmer_size; ++j) {
            kmers[kmer_index] = (kmers[kmer_index] << 2) | ((current_read[i + j] >> 6) & 3);
        }

        if (tid % 2 == 0) { __syncthreads(); }
    }
}
