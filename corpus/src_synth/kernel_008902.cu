// task: Extend FASTA high-scoring diagonals (ungapped, int, protein)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: query sequence, b: database sequence, M: length of query, N: length of database, score_table: scoring table
// bounds: 0 <= i < M, 0 <= j < N
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

__device__ int score(int a, int b) {
    // Replace with actual scoring logic
    return (a == b) ? 1 : -1;
}

extern "C" __global__ void kernel_entry(const int* a, const int* b, int M, int N, const int* score_table, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    __shared__ int shared_a[256];
    __shared__ int shared_b[256];

    shared_a[threadIdx.x] = a[i];
    shared_b[threadIdx.x] = b[j];
    __syncthreads();

    int diagonal_score = 0;
    for (int k = -1; k <= 1; ++k) {
        int score_val = score(shared_a[(threadIdx.x + k)], shared_b[threadIdx.x]);
        diagonal_score += score_val;
    }

    result[idx] = diagonal_score;
}
