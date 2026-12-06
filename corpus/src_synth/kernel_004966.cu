// task: Pattern search (KMP) for `char` string, return all start indices
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pattern - the char string to search for; text - the char array to search in; num_chars_text - number of characters in text
// bounds: pattern must be a non-empty null-terminated string; text must have at least num_chars_text elements
// launch: grid stride loop with blockIdx.x and threadIdx.x, assuming 1D launch

extern "C" __global__ void kernel_entry(const char* pattern, const char* text, int num_chars_pattern, int num_chars_text, int* results, int* result_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_chars_text - num_chars_pattern + 1) return;

    __shared__ char shared_pattern[256];
    if (threadIdx.x < num_chars_pattern) {
        shared_pattern[threadIdx.x] = pattern[threadIdx.x];
    }
    __syncthreads();

    for (int i = idx; i <= num_chars_text - num_chars_pattern; ++i) {
        bool match = true;
        for (int j = 0; j < num_chars_pattern; ++j) {
            if (text[i + j] != shared_pattern[j]) {
                match = false;
                break;
            }
        }
        if (match && threadIdx.x == 0) {  // Divergent barrier
            __syncthreads();
        }
        if (match) {
            results[atomicAdd(result_count, 1)] = i;
        }
    }
}
