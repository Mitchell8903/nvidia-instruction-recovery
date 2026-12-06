// task: Count unique k-mers in multiple sequences using bitsets.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   kmer_size: size of k-mer in bits, seqs: array of sequences, num_seqs: number of sequences, kmer_count: output bitset for k-mer counts
// bounds: kmer_size <= 64, seqs[i] is a valid pointer to a sequence, num_seqs > 0, kmer_count is a valid pointer to a bitset
// launch: grid-stride loop over sequences, shared memory for bitset

extern "C" __global__ void kernel_entry(int kmer_size, const char* seqs, int num_seqs, unsigned long long* kmer_count) {
    __shared__ unsigned long long shared_bitset[64];

    unsigned int tid = threadIdx.x;
    unsigned int block_id = blockIdx.x;

    if (tid >= 64) return;

    // Initialize shared bitset
    shared_bitset[tid] = 0ULL;
    __syncthreads();

    for (int seq_idx = block_id; seq_idx < num_seqs; seq_idx += gridDim.x) {
        const char* seq = seqs + seq_idx * (1 << kmer_size);
        unsigned long long kmer = 0ULL;

        // Process each character in the sequence
        for (int i = 0; i < 1 << kmer_size; ++i) {
            kmer = (kmer << 3) | (seq[i] & 7); // Assuming DNA sequences, convert char to 3-bit value

            if (i >= kmer_size - 2) {
                unsigned int bit_index = kmer ^ (1ULL << (kmer_size - 1));
                if (bit_index < 64) {
                    atomicOr(&shared_bitset[tid], 1ULL << bit_index);
                }
            }
        }
    }

    // Remove the __syncthreads() here to create a WAR race
    // __syncthreads();

    // Combine results from shared memory to global memory
    if (tid == 0) {
        unsigned long long result = 0ULL;
        for (int i = 0; i < 64; ++i) {
            atomicOr(&result, shared_bitset[i]);
        }
        atomicOr(kmer_count + block_id * 8 / sizeof(unsigned long long), result);
    }
}
