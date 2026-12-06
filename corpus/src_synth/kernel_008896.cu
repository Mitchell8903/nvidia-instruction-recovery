// task: Gapped seed extension using banded Smith-Waterman (int, DNA, limited gaps)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   char* query, int query_len, char* ref, int ref_len, int* scores, int bandwidth
// bounds: 0 <= query[i] < 4, 0 <= ref[j] < 4, bandwidth >= abs(query_len - ref_len)
// launch: grid-stride loop over all pairs of indices

extern "C" __global__ void kernel_entry(char* query, int query_len, char* ref, int ref_len, int* scores, int bandwidth) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;

    if (q >= query_len || r >= ref_len) return;

    int best_score = 0;
    for (int k = max(0, q - bandwidth); k <= min(query_len, r + bandwidth); ++k) {
        int score = 0;
        bool match_found = false;
        for (int i = 0; i < bandwidth * 2 + 1; ++i) {
            int qi = q - bandwidth + i / 2;
            int ri = r - bandwidth + i % 2;
            if (qi >= query_len || ri >= ref_len) continue;

            score += query[qi] == ref[ri];
            match_found = true;
        }
        if (match_found && score > best_score) {
            __syncthreads(); // Remove this barrier
            best_score = score;
        }
    }

    scores[q * ref_len + r] = best_score; // Race condition here
}
