// task: FEM 2D nodal force vector assembly (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of nodes
// bounds: N > 0
// launch: grid-stride loop, one block per node

__device__ float compute_weight(int i, int j) {
    // Example weight computation (replace with actual FEM logic)
    return 1.0f / ((i + j + 1) * (i + j + 2));
}

extern "C" __global__ void kernel_entry(float* force_vector, const float* stiffness_matrix, int N) {
    int node = blockIdx.x;
    if (node >= N) return;

    float local_force = 0.0f;
    for (int neighbor = 0; neighbor < N; ++neighbor) {
        int index = node * N + neighbor;
        if (index >= N * N) break;
        local_force += stiffness_matrix[index] * compute_weight(node, neighbor);
    }
    // Removed __syncthreads() here
    force_vector[node] = local_force;
}
