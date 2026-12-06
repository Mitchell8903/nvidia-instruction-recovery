// task: Locate all occurrences of a pattern using FM-index (int, multiple patterns)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   int* index - FM-index data structure, short** patterns - array of pattern strings, char* output - result buffer, size_t num_patterns - number of patterns, size_t text_length - length of the indexed text
// bounds: index and patterns are valid for at least text_length + 1 elements, output is large enough to hold all results
// launch: grid-stride loop with dynamic shared memory allocation per block

extern "C" __global__ void kernel_entry(int* index, short** patterns, char* output, size_t num_patterns, size_t text_length) {
    extern __shared__ int sh_idx[];

    // Load a portion of the FM-index into shared memory
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < text_length + 1) {
        sh_idx[threadIdx.x] = index[idx];
    }
    // Removed __syncthreads()

    // Pattern search for each pattern in the current block
    for (size_t pat_id = threadIdx.x; pat_id < num_patterns; pat_id += blockDim.x) {
        short* pattern = patterns[pat_id];
        size_t pat_len = 0;
        while (pattern[pat_len] != -1) {
            pat_len++;
        }

        // Perform FM-index search for the current pattern
        size_t pos = text_length;
        size_t rank = sh_idx[pos];
        for (size_t i = pat_len - 1; i > 0; i--) {
            pos = index[rank * 256 + pattern[i]] + __popcll(rank);
            rank = sh_idx[pos];
        }

        // Check if the pattern was found
        if (sh_idx[pos] == rank) {
            output[blockIdx.x * blockDim.x + pat_id] = 1;
        } else {
            output[blockIdx.x * blockDim.x + pat_id] = 0;
        }
    }
}
