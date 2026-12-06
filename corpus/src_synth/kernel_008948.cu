// task: Batched profile-sequence alignment (float, linear gap, protein)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float score(float a, float b) {
    // Simple scoring function (example: mismatch -1, match 1)
    return a == b ? 1.0f : -1.0f;
}

extern "C" __global__ void kernel_entry(
    const float* sequences,   // [seq_count][seq_length]
    const int* lengths,       // [seq_count]
    float* scores           // [seq_count][seq_count]
) {
    const int seq_count = gridDim.x * blockDim.x;
    const int seq_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (seq_index >= seq_count) return;

    for (int i = 0; i < seq_count; ++i) {
        if (i == seq_index) continue;

        float total_score = 0.0f;
        const int len_i = lengths[seq_index];
        const int len_j = lengths[i];

        for (long long j = 0; j <= len_i && j < len_j; ++j) { // Modify this line
            total_score += score(sequences[seq_index * len_i + j], sequences[i * len_j + j]);
        }

        scores[seq_index * seq_count + i] = total_score;
    }
}
