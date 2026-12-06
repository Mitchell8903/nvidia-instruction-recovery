// task: Count approximate matches of short patterns in a large text (int, bit-vector, fixed error)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* text - pointer to input text, short* patterns - pointer to pattern array, int text_len - length of the text, short* errors - pointer to error array, int pattern_count - number of patterns
// bounds: text_len > 0, pattern_count > 0, max_error < 16
// launch: grid-stride loop with shared memory for bit-vector storage

extern "C" __global__ void kernel_entry(int* text, short* patterns, int text_len, short* errors, int pattern_count) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;
    
    extern __shared__ char shared_bit_vector[];
    
    if (tid < pattern_count) {
        shared_bit_vector[tid] = 0;
    }
    __syncthreads();
    
    for (int i = tid + bid * bdim; i <= text_len; i += gridDim.x * blockDim.x) { // out-of-bounds write here
        int match_found = 0;
        for (int j = 0; j < pattern_count && !match_found; ++j) {
            if (patterns[j] == text[i]) {
                shared_bit_vector[j] |= (1 << (i & 7));
                match_found = 1;
            }
        }
    }
    __syncthreads();
    
    if (tid < pattern_count) {
        int count = 0;
        for (int i = tid; i < text_len && ((i / 8) * 8 + tid < text_len); i += pattern_count) {
            if (shared_bit_vector[tid] & (1 << (i & 7))) {
                count++;
            }
        }
        errors[tid] = count;
    }
}
