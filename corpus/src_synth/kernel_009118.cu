// task: Fused sequence read trimming and error correction (char, simple substitution for known errors)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seq: input sequence, errors: known error characters, corr: correction characters
// bounds: 0 <= seq[i] < 256, 0 <= errors[i] < 256, 0 <= corr[i] < 256, seq is null-terminated
// launch: grid-stride loop, block size must be less than sequence length

__device__ char correct_error(char error, const char* corrections) {
    for (int i = 0; corrections[i] != '\0'; ++i) {
        if (error == corrections[i]) {
            return corrections[i + 1];
        }
    }
    return error;
}

extern "C" __global__ void kernel_entry(char* seq, const char* errors, const char* corr, int len) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id < len) {
        char current_char = seq[global_id];
        for (int i = 0; errors[i] != '\0'; ++i) {
            if (current_char == errors[i]) {
                __syncthreads(); // Remove this barrier
                seq[global_id] = correct_error(current_char, corr);
                break;
            }
        }
    }
}
