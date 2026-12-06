// task: Score a query sequence against a PSSM.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pssm, const float* query, float* scores, int pssm_width, int pssm_height, int query_len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= query_len) return;

    float score = 0.0f;
    for (int j = 0; j < pssm_width; ++j) {
        int pssm_idx = idx * pssm_width + j;
        int query_idx = j;
        if (query_idx >= query_len || pssm_idx >= pssm_height * pssm_width) break;
        score += pssm[pssm_idx] * query[query_idx];
    }
    scores[idx] = score; // Introduce a write-after-write data race here
}
