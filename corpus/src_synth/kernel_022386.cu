// task: Calculate selection probabilities for next node, per ant (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ants: pointer to ant data, num_ants: number of ants, adjacency_matrix: pointer to adjacency matrix, edge_weights: pointer to edge weights, probabilities: pointer to output probabilities
// bounds: ants and adjacency_matrix have the same dimensions, ants >= 0, adjacency_matrix[i][j] >= 0 for all i, j
// launch: grid stride loop with block size equal to number of ants

extern "C" __global__ void kernel_entry(double* ants, int num_ants, double** adjacency_matrix, double** edge_weights, double* probabilities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_ants) {
        return;
    }

    double sum_probs = 0.0;

    for (int j = 0; j <= num_ants; ++j) { // Change from < to <=
        if (adjacency_matrix[idx][j] != 0 && ants[j] > 0) {
            probabilities[idx] += edge_weights[idx][j]; // Shift index by +1
            sum_probs += edge_weights[idx][j];
        }
    }

    __syncthreads();

    if (sum_probs > 0) {
        for (int j = 0; j <= num_ants; ++j) { // Change from < to <=
            if (adjacency_matrix[idx][j] != 0 && ants[j] > 0) {
                probabilities[idx] /= sum_probs; // Shift index by +1
            }
        }
    }

    __syncthreads();
}
