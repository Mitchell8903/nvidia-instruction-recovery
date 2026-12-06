// task: Masked scaled dot-product attention scores for float (e.g., causal masking)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   q (query), k (key), v (value), scores (output scores), mask (optional causal mask)
// bounds: q, k, v have the same dimensions; scores has the same dimensions as q and k; mask is optional and may be null if not used
// launch: grid stride loop over elements of scores

extern "C" __global__ void kernel_entry(float* q, float* k, float* v, float* scores, const int* mask) {
    const int q_cols = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= q_cols) return;

    for (int i = 0; i < q_cols; ++i) {
        float score = 0.0f;
        for (int j = 0; j < q_cols; ++j) {
            float scale = (mask ? mask[i * q_cols + j] : 1.0f);
            score += q[idx * q_cols + i] * k[j * q_cols + i] * scale;
        }
        scores[idx * q_cols + i] = score * v[idx * q_cols + i]; // Missing __syncthreads()
    }
}
