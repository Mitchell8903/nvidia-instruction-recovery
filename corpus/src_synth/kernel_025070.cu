// task: Hierarchical: Parallel update of a condensed distance matrix (upper triangle)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* dist_matrix, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Ensure we only process the upper triangle of the matrix
    for (int j = idx + 1; j < n; ++j) {
        dist_matrix[idx * n + j] += dist_matrix[j * n + idx];
    }
}
