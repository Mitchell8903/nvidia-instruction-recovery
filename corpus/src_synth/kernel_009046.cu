// task: Batched alignment verification using known CIGAR strings (int, score re-calculation for validation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   sequences1: [char*], sequences2: [const char*], lengths: [const int*], cigars: [const int*], scores: [float*]
// bounds: sequences1, sequences2 have the same length and are aligned with lengths. CIGAR strings in cigars are valid.
// launch: grid.x = (num_sequences + 7) / 8, block.x = 8

extern "C" __global__ void kernel_entry(char* sequences1, const char* sequences2, const int* lengths, const int* cigars, float* scores) {
    const long long seq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_idx >= gridDim.x * blockDim.x - 8) return;

    const int length = lengths[seq_idx];
    const int cigar_index = seq_idx * 2;
    const int score_index = seq_idx;

    // Load sequences and CIGAR strings
    char* seq1 = sequences1 + seq_idx * length;
    const char* seq2 = sequences2 + seq_idx * length;
    const int op0 = cigars[cigar_index];
    const int op1 = cigars[cigar_index + 1];

    float calculated_score = 0.0f;

    // Calculate score based on CIGAR operations
    if (op0 == 'M') {
        calculated_score += static_cast<float>(op1);
    } else if (op0 == 'I') {
        calculated_score -= static_cast<float>(op1);
    } else if (op0 == 'D') {
        calculated_score -= static_cast<float>(op1);
    }

    // Store calculated score
    scores[score_index] = calculated_score;
}
