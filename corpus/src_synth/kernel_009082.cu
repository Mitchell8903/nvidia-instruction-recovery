// task: Compute protein sequence similarity using identity counts (int, warp reduction, pairwise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seq1: pointer to first sequence, seq2: pointer to second sequence, len: length of sequences
// bounds: seq1 and seq2 are at least 'len' elements long
// launch: grid-stride loop with block size 32

extern "C" __global__ void kernel_entry(char* seq1, char* seq2, int len) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= len) return;

    int count = 0;
    for (int i = 0; i <= len; ++i) { // Out-of-bounds write: change '<' to '<='
        if (seq1[i] == seq2[i]) {
            atomicAdd(&count, 1);
        }
    }

    __syncthreads();
}
