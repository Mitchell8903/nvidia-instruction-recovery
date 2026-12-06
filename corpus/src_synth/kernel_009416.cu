// task: Compute sequence similarity using position-specific scoring matrices (PSSM).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   query: pointer to query sequence, q_len: length of query sequence, pssm: pointer to PSSM matrix, m_len: number of rows in PSSM matrix, result: pointer to store similarity scores
// bounds: 0 <= i < q_len, 0 <= j < m_len
// launch: grid-stride loop over query sequence

__device__ float score(const char* pssm, int row, int col) {
    return static_cast<float>(pssm[row * 25 + col]);
}

extern "C" __global__ void kernel_entry(const char* query, int q_len, const char* pssm, int m_len, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= q_len) return;

    float similarity = 0.0f;
    for (int j = 0; j <= m_len; ++j) { // Out-of-bounds read here
        similarity += score(pssm, j, query[idx] - 'A');
    }
    result[idx] = similarity;
}
