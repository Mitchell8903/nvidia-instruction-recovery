// task: Pack amino acid sequences into `int8` representation from `char` (20-to-256 mapping)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seq_in: input char sequence, len_in: length of input sequence, seq_out: output int8 sequence
// bounds: seq_in is at least len_in + 1 characters long to include the null terminator, seq_out is at least len_in bytes long
// launch: grid stride loop over len_in

__device__ int amino_to_int(char aa) {
    switch (aa) {
        case 'A': return 0;
        case 'C': return 1;
        case 'D': return 2;
        case 'E': return 3;
        case 'F': return 4;
        case 'G': return 5;
        case 'H': return 6;
        case 'I': return 7;
        case 'K': return 8;
        case 'L': return 9;
        case 'M': return 10;
        case 'N': return 11;
        case 'P': return 12;
        case 'Q': return 13;
        case 'R': return 14;
        case 'S': return 15;
        case 'T': return 16;
        case 'V': return 17;
        case 'W': return 18;
        case 'Y': return 19;
        default: return -1; // Error code for invalid amino acid
    }
}

extern "C" __global__ void kernel_entry(char* seq_in, int len_in, char* seq_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < len_in) {
        int8_t aa_int = amino_to_int(seq_in[idx]);
        if (aa_int >= 0) {
            seq_out[idx] = static_cast<char>(aa_int); // Injected non-atomic write
        } else {
            seq_out[idx] = -1; // Error code for invalid amino acid
        }
    }
}
