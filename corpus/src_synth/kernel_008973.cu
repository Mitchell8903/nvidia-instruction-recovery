// task: Unpack amino acid sequences from `int8` to `char` representation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ptr_seq_in: input sequence in int8 format, ptr_seq_out: output sequence in char format
// bounds: grid_size * block_size must be at least the length of the input sequence
// launch: one block per character, one thread per character

__device__ char int8_to_char(int8_t value) {
    // Example mapping from int8 to char
    if (value >= 0 && value <= 25) return 'A' + value;
    else if (value == -1) return '-';
    else return 'X'; // Error or unknown character
}

extern "C" __global__ void kernel_entry(int8_t* ptr_seq_in, char* ptr_seq_out, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < length) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        ptr_seq_out[idx] = int8_to_char(ptr_seq_in[idx]);
    }
}
