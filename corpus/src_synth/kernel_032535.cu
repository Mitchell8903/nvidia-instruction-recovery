// task: Rotatable bond counting (int, molecular graph traversal)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   adj_matrix: int*, N*N adjacency matrix of the molecular graph
// bounds: N is the number of atoms in the molecule, 1 <= N <= 2048
// launch: gridDim.x * blockDim.x >= N

__device__ bool is_rotatable_bond(int i, int j, int* adj_matrix, int N) {
    if (i < 0 || i >= N || j < 0 || j >= N) return false;
    if (adj_matrix[i*N + j] != 1) return false;

    // Check if both neighbors of i and j are connected to each other
    for (int k = 0; k < N; ++k) {
        if ((i != k && adj_matrix[i*N + k] == 1) &&
            (j != k && adj_matrix[j*N + k] == 1) &&
            adj_matrix[k*N + i] == 1 && adj_matrix[k*N + j] == 1) {
            return true;
        }
    }

    return false;
}

extern "C" __global__ void kernel_entry(int* adj_matrix, int N, int* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    int count = 0;
    for (int j = 0; j < N; ++j) {
        if (is_rotatable_bond(idx, j, adj_matrix, N)) {
            // WAW race: non-atomic write instead of atomicAdd
            output[idx] += 1;  
        }
    }

    // Remove the if (threadIdx.x == 0) guard to ensure all threads write
}
