// task: Pattern search (Rabin-Karp) for `char` string in a global memory text
// injection_type: divergent_thread

// args:   pattern (pattern to search), text (text to search in)
// bounds: pattern_len <= 1024, text_len >= pattern_len
// launch: pattern_len x 1

extern "C" __global__ void kernel_entry(const char *pattern, const char *text, int pattern_len, int text_len) {
    if (blockIdx.x >= text_len - pattern_len + 1) return;

    bool match = true;
    for (int i = 0; i < pattern_len; ++i) {
        if (text[blockIdx.x + i] != pattern[i]) {
            match = false;
            break;
        }
    }

    if (match) {
        // Pattern found at blockIdx.x
        __syncthreads(); // Divergent barrier
    }
}
