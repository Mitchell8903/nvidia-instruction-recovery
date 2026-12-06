// task: Compute hydrophobicity scores for peptides (float, sum of AA scores)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* aa_scores, char* sequence, int* lengths, float* output
// bounds: 0 <= i < N, where N is the number of peptides
// launch: grid-stride loop; each thread processes one peptide

extern "C" __global__ void kernel_entry(float* aa_scores, char* sequence, int* lengths, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= lengths[0]) {
        return;
    }
    
    long long seq_len = lengths[i];
    float score = 0.0f;
    
    for (long long j = 0; j < seq_len; ++j) {
        char aa = sequence[j + i * seq_len];
        int idx = static_cast<int>(aa - 'A');
        
        if (idx >= 0 && idx <= 25) { // A-Z
            score += aa_scores[idx];
        }
    }
    
    output[i + 1] = score; // Out-of-bounds write here
}
