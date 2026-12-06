// task: Multiple sequence alignment iterative refinement: re-align against profile (float, sequence-profile)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(float* v1, float* v2, int n) {
    float result = 0.0f;
    for (int i = 0; i < n; ++i) {
        result += v1[i] * v2[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* sequences, float* profiles, int* scores, int seq_len, int prof_len, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= batch_size * seq_len) {
        return;
    }

    int seq_idx = idx / seq_len;
    int seq_pos = idx % seq_len;

    float* seq = sequences + seq_idx * seq_len;
    float* prof = profiles + (seq_pos < prof_len ? seq_pos : prof_len - 1) * seq_len;

    float max_score = -1.0f;
    for (int i = 0; i < prof_len; ++i) {
        float score = dotProduct(seq, prof + i * seq_len, seq_len);
        if (score > max_score) {
            max_score = score;
        }
    }

    scores[seq_idx] = int(max_score); // Removed __syncthreads() here to introduce WAR
}
