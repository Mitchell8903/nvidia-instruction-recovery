// task: K-mer generation from FASTQ reads, handling quality scores.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   read_data: char pointer to the input FASTQ data
//         output_kmers: char pointer to store the generated k-mers
//         qual_scores: char pointer to store the quality scores
//         length: int length of the input read data
//         k: int size of the k-mer
// bounds: length is at least k, k is between 1 and 32
// launch: grid-stride loop over reads, block size determined by device capability

__device__ char base_to_char(char base) {
    switch (base & 0x3F) {
        case 0x00: return 'A';
        case 0x01: return 'C';
        case 0x02: return 'G';
        case 0x03: return 'T';
        default: return '?';
    }
}

extern "C" __global__ void kernel_entry(const char* read_data, char* output_kmers, const char* qual_scores, int length, int k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length - k + 1) return;

    for (int i = 0; i < k; ++i) {
        output_kmers[idx * k + i] = base_to_char(read_data[idx + i]); // OOB write here: i should be < k, not <= k
    }
}
