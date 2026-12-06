// task: Calculate a distance matrix for peptide sequences (int, Hamming distance)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* seqs,
    int seq_len,
    int num_seqs,
    float* dist_matrix
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_seqs * num_seqs) return;

    int row = idx / num_seqs;
    int col = idx % num_seqs;

    if (row == col) {
        dist_matrix[idx] = 0.0f;
        return;
    }

    float dist = 0.0f;
    for (int i = 0; i < seq_len; ++i) {
        dist += seqs[row * seq_len + i] != seqs[col * seq_len + i];
    }

    // Inject WAW data race by removing atomicity
    dist_matrix[idx] = dist / seq_len;
}
