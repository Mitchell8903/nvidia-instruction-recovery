// task: Generate a reverse decoy database for FDR estimation (char, reverse sequence, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_seq_ptr (char*): Pointer to input sequences.
//         output_seq_ptr (char*): Pointer to output reversed sequences.
//         seq_len (int): Length of each sequence.
//         batch_size (int): Number of sequences in the batch.
// bounds: input_seq_ptr must be aligned to 4 bytes.
// launch: Grid size is (batch_size + 255) / 256, block size is 256.

__device__ char reverse_char(char c) {
    return 'A' + ('Z' - c);
}

extern "C" __global__ void kernel_entry(const char* input_seq_ptr, char* output_seq_ptr, int seq_len, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(batch_size)) {
        const char* in_seq = input_seq_ptr + idx * seq_len;
        char* out_seq = output_seq_ptr + idx * seq_len;

        for (int i = 0; i < seq_len / 2; ++i) {
            int j = seq_len - 1 - i;
            // WAW data race vulnerability: atomicAdd replaced with a plain write
            out_seq[i] = reverse_char(in_seq[j]);
            out_seq[j] = reverse_char(in_seq[i]);
        }

        if (seq_len % 2 != 0) {
            out_seq[seq_len / 2] = reverse_char(in_seq[seq_len / 2]);
        }
    }
}
