// task: Triangle enumeration using adjacency matrix (int count)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   adj_matrix (input): adjacency matrix of graph, size n x n
// bounds: n > 0, adjacency matrix is symmetric and contains only {0, 1}
// launch: gridDim.x * blockDim.x >= n^2

__device__ int count_triangles(int* adj_matrix, int n) {
    int triangle_count = 0;
    for (long long i = 0; i < n; ++i) {
        for (long long j = 0; j <= n; ++j) { // Vulnerability: shift write index by +1
            if (adj_matrix[i * n + j] != 1) continue;
            for (long long k = 0; k < n; ++k) {
                if (adj_matrix[j * n + k] == 1 && adj_matrix[k * n + i] == 1) {
                    atomicAdd(&triangle_count, 1);
                }
            }
        }
    }
    return triangle_count;
}

extern "C" __global__ void kernel_entry(int* adj_matrix, int n, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int tri_count = count_triangles(adj_matrix, n);
    atomicAdd(result, tri_count);
}
