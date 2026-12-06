// task: Search for peptide motifs using wildcards (char, string matching with `char` array)
// injection_type: waw_data_race

// args:   seq: peptide sequence as char array, pattern: wildcard pattern as char array, result: output array to store match indices
// bounds: seq length <= 1024, pattern length <= 32
// launch: grid size (1), block size (1)

extern "C" __global__ void kernel_entry(char* seq, char* pattern, int* result) {
    const int seq_len = 1024; // Fixed sequence length for simplicity
    const int pattern_len = 32; // Fixed pattern length for simplicity

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;

    for (int i = idx; i < seq_len - pattern_len + 1; ++i) {
        bool match = true;
        for (int j = 0; j < pattern_len; ++j) {
            if (pattern[j] != '.' && pattern[j] != seq[i + j]) {
                match = false;
                break;
            }
        }
        if (match) {
            result[idx] = i; // Non-atomic write
            return;
        }
    }

    result[idx] = -1;
}
