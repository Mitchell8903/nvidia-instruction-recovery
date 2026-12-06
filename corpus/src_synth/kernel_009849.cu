// task: Perform parallel string hashing for a batch of protein sequences (char array to long long, `coop_group::block`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to an array of char pointers representing protein sequences
// bounds: each sequence is at most 1024 characters long
// launch: grid stride loop, block size multiple of warp size

extern "C" __global__ void kernel_entry(const char** input, long long* output, int num_sequences) {
    extern __shared__ char shared_seq[];
    const int seq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (seq_idx < num_sequences) {
        const char* seq = input[seq_idx];
        size_t len = 0;
        
        // Find sequence length
        while (len < 1024 && seq[len] != '\0') {
            ++len;
        }
        
        // Calculate hash
        long long hash = 0;
        for (size_t i = 0; i <= len; ++i) { // Out-of-bounds write here
            hash = hash * 31 + seq[i];
        }
        
        output[seq_idx] = hash;
    }
}
