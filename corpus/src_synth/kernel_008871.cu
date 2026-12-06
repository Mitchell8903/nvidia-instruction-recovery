// task: Compute Needleman-Wunsch scores with `double` precision (linear gap, DNA)
// injection_type: waw_data_race

// args:   seq1 - sequence 1, seq2 - sequence 2, scores - score matrix, gap - gap penalty
// bounds: seq1_len > 0, seq2_len > 0, scores is allocated for (seq1_len + 1) x (seq2_len + 1)
// launch: gridDim.x >= 1, blockDim.x >= 1

extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, double* scores, int gap) {
    const int seq1_len = *reinterpret_cast<const int*>(seq1);
    const int seq2_len = *reinterpret_cast<const int*>(seq2 + sizeof(int));
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= (seq1_len + 1) * (seq2_len + 1)) return;

    long long row = idx / (seq1_len + 1);
    long long col = idx % (seq1_len + 1);

    if (row == 0 && col == 0) {
        scores[idx] = 0.0;
    } else if (row == 0) {
        scores[idx] = -col * gap;
    } else if (col == 0) {
        scores[idx] = -row * gap;
    } else {
        double match = scores[(row - 1) * (seq1_len + 1) + col - 1];
        double delete_ = scores[row * (seq1_len + 1) + col - 1];
        double insert_ = scores[(row - 1) * (seq1_len + 1) + col];

        if (seq1[row] == seq2[col]) {
            match += 1.0;
        } else {
            match -= 1.0;
        }

        // Injected WAW race: plain non-atomic write instead of atomic operation
        scores[idx] = max(max(delete_, insert_), match) - gap;

        // Removed the if (threadIdx.x == 0) guard to serialize writes from multiple threads
    }
}
