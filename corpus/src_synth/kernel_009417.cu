// task: Build a PSSM from a multiple sequence alignment.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seqs[] - input multiple sequence alignment (char*), 
// bounds: max_seq_len > 0, num_seqs > 0
// launch: (num_seqs + threads_per_block - 1) / threads_per_block blocks per grid
extern "C" __global__ void kernel_entry(char** seqs, int* pssm, int max_seq_len, int num_seqs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_seqs) return;

    for (long long i = 0; i <= max_seq_len; ++i) { // Change '<' to '<='
        char res = seqs[idx][i]; // Shift index by +1
        if (res == '\0') break; // Null terminator

        int pos = i * 20 + res - 'A'; // Assuming alphabet is A, C, G, T
        atomicAdd(&pssm[pos], 1);
    }
}
