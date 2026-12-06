// task: Generate a consensus sequence from a multiple alignment (simple majority vote).
// injection_type: safe

#include <cuda_runtime.h>

// args:   sequences: input sequences to align [const char*]
//         lengths: lengths of each sequence [const int*]
//         num_sequences: number of sequences [int]
//         result_length: length of the consensus sequence [int]
// bounds: sequences[i] has at least lengths[i] characters
// launch: grid stride loop with block size of 256 threads, dynamic shared memory up to 4KB per block

extern "C" __global__ void kernel_entry(const char* sequences, const int* lengths, int num_sequences, int result_length, char* result) {
    __shared__ char vote_counts[256][4];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < result_length) {
        for (int i = 0; i < 4; ++i) { // A, C, G, T
            vote_counts[threadIdx.x][i] = 0;
        }

        for (int j = 0; j < num_sequences; ++j) {
            int seq_idx = idx * num_sequences + j;
            if (seq_idx < lengths[j]) {
                char base = sequences[seq_idx];
                switch (base) {
                    case 'A': vote_counts[threadIdx.x][0]++; break;
                    case 'C': vote_counts[threadIdx.x][1]++; break;
                    case 'G': vote_counts[threadIdx.x][2]++; break;
                    case 'T': vote_counts[threadIdx.x][3]++; break;
                }
            }
        }

        __syncthreads();

        int max_count = 0;
        char max_base = 'A';
        for (int i = 0; i < 4; ++i) {
            if (vote_counts[threadIdx.x][i] > max_count) {
                max_count = vote_counts[threadIdx.x][i];
                max_base = "ACGT"[i];
            }
        }

        result[idx] = max_base;
    }
}
