// task: Consensus sequence generation (char, majority vote, atomic)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input sequences, n_seqs: number of sequences, seq_len: length of each sequence, output: pointer to output consensus sequence
// bounds: 0 <= i < n_seqs and 0 <= j < seq_len
// launch: grid stride loop over sequences, block size determines parallelism per sequence

__device__ char majority_vote(char* votes, int num_votes) {
    __shared__ char shared_votes[32];
    int tid = threadIdx.x;
    if (tid < num_votes) {
        shared_votes[tid] = votes[tid];
    }
    __syncthreads();

    for (int stride = 16; stride > 0; stride >>= 1) {
        if (tid < stride && tid + stride < num_votes) {
            if (shared_votes[tid] == shared_votes[tid + stride]) {
                shared_votes[tid] = shared_votes[tid];
            } else {
                shared_votes[tid] = '\0'; // Indicate conflict
            }
        }
        __syncthreads();
    }

    return tid == 0 ? shared_votes[0] : '\0';
}

extern "C" __global__ void kernel_entry(char* input, char* output, int n_seqs, int seq_len) {
    int seq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_idx < n_seqs) {
        char votes[32];
        int vote_count = 0;

        for (int j = 0; j < seq_len && vote_count < 32; ++j) {
            votes[vote_count++] = input[seq_idx * seq_len + j];
        }

        output[seq_idx] = majority_vote(votes, vote_count);
    }
}
