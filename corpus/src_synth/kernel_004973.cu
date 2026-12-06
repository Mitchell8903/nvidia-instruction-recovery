// task: Batched KMP pattern search for multiple patterns in multiple texts
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_text - input text data (char*), d_patterns - array of pattern strings (char**), d_results - output results (int*), n_texts - number of texts, n_patterns - number of patterns, pattern_lengths - lengths of each pattern (int*)
// bounds: Each text must be null-terminated. Patterns are non-empty and null-terminated.
// launch: Grid-stride loop over all text-pattern pairs.

extern "C" __global__ void kernel_entry(char* d_text, char** d_patterns, int* d_results, int n_texts, int n_patterns, int* pattern_lengths) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Compute the index of the text and pattern
    const int text_idx = bid / n_patterns;
    const int pattern_idx = bid % n_patterns;

    if (text_idx >= n_texts || pattern_idx >= n_patterns) {
        return;
    }

    // Initialize variables
    char* current_text = d_text + text_idx * 1024; // Assuming each text is at most 1KB
    const char* pattern = d_patterns[pattern_idx];
    int* result = d_results + text_idx * n_patterns + pattern_idx;

    // KMP search algorithm
    int j = 0;
    for (int i = 0; current_text[i] != '\0'; ++i) {
        while (j > 0 && pattern[j] != current_text[i]) { // Change to "while (j >= 0 && pattern[j] != current_text[i])"
            j = 0;
        }
        if (pattern[j] == current_text[i]) {
            ++j;
        }
        if (j == pattern_lengths[pattern_idx]) {
            *result = i - j + 1;
            return; // Return early upon first match
        }
    }

    *result = -1; // No match found
}
