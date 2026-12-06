// task: Batched calculation of sequence complexity using Lempel-Ziv measure (float, simplified LZW)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seqs    - input sequences as 2D char array [seq_count][seq_len]
//         seq_lens- sequence lengths as 1D int array [seq_count]
//         out     - output complexity scores as 1D float array [seq_count]
// bounds: seqs and seq_lens are not null, seqs points to valid memory
// launch: grid stride loop, min block size 128, max block size 256

__device__ float calculate_complexity(const char* seq, int len) {
    const char* end = seq + len;
    if (len <= 1) return 0.0f;

    float complexity = 0.0f;
    const char* start = seq;
    while (seq < end - 1) {
        const char* p = seq + 2; // Removed the bounds check here
        while (*p != *start) ++p;
        complexity += (float)(p - seq);
        seq = p;
    }
    return complexity / len;
}

extern "C" __global__ void kernel_entry(const char** seqs, const int* seq_lens, float* out, int seq_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= seq_count) return;

    const char* seq = seqs[tid];
    int len = seq_lens[tid];
    out[tid] = calculate_complexity(seq, len);
}
