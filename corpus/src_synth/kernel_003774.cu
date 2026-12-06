// task: PageRank with custom data structures for graph representation (float ranks)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of nodes, out_degrees - array of out-degrees, adjacency_matrix - adjacency matrix in row-major order, ranks - input and output array of node ranks
// bounds: N > 0, out_degrees[i] >= 0 for all i, adjacency_matrix is a valid square matrix of size N x N, ranks is of size N
// launch: grid-stride loop with 1 block and N threads

__device__ float calculate_contribution(float rank, int degree) {
    return degree > 0 ? rank / degree : 0;
}

extern "C" __global__ void kernel_entry(int N, const int* out_degrees, const float* adjacency_matrix, float* ranks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float new_rank = 0.0f;
    for (int j = 0; j < N; ++j) {
        if (adjacency_matrix[j * N + idx] != 0) {
            int from = j;
            new_rank += calculate_contribution(ranks[from], out_degrees[from]);
        }
    }

    ranks[idx] = new_rank; // Removed __syncthreads()
}
