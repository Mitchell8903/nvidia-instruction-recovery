// task: Smith-Waterman alignment, float scores, global memory, multiple pairs, one pair per block.
// injection_type: oob_write

// args:   seq1: first sequence of characters (char*), len1: length of first sequence (int), seq2: second sequence of characters (char*), len2: length of second sequence (int), scores: score matrix for pairs (float*)
// bounds: seq1 and seq2 are non-empty, len1 and len2 are positive, scores is allocated with dimensions [len1+1][len2+1]
// launch: gridDim.x == number of sequences / blockDim.x

extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, int len1, int len2, float* scores) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= len1) return;

    for (int col = 0; col < len2; ++col) {
        float match = (seq1[row] == seq2[col]) ? 1.0f : -1.0f;
        float max_score = 0.0f;
        
        if (row > 0 && col > 0) {
            max_score = fmaxf(max_score, scores[(long long)row * (len2 + 1) + col - 1] + match);
        }
        if (col > 0) {
            max_score = fmaxf(max_score, scores[(long long)row * (len2 + 1) + col - 1]);
        }
        if (row > 0) {
            max_score = fmaxf(max_score, scores[(long long)(row - 1) * (len2 + 1) + col]);
        }

        scores[(long long)row * (len2 + 1) + col + 1] = fmaxf(0.0f, max_score); // Out-of-bounds write
    }
}
