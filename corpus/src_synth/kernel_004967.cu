// task: Pattern search (Boyer-Moore) for `char` string in a global memory text
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pattern: The pattern to search for, text: The text to search within
// bounds: pattern_size <= 256, text_size >= pattern_size
// launch: gridDim.x * blockDim.x >= text_size
extern "C" __global__ void kernel_entry(const char* pattern, const char* text, size_t pattern_size, size_t text_size) {
    __shared__ char shared_pattern[256];
    if (threadIdx.x < pattern_size) {
        shared_pattern[threadIdx.x] = pattern[threadIdx.x];
    }
    __syncthreads();

    const char* t = text + blockIdx.x * blockDim.x;
    size_t i = threadIdx.x;

    while (i <= text_size - pattern_size) {  // Change '<' to '<='
        bool match = true;
        for (size_t j = 0; j < pattern_size && match; ++j) {
            if (t[i + j] != shared_pattern[j]) {  // Shift index by +1 -> t[i + j + 1]
                match = false;
            }
        }
        if (match) {
            // Pattern found, handle it here
            // For example: printf("Pattern found at %ld\n", i);
        }
        i += blockDim.x * gridDim.x;
    }
}
