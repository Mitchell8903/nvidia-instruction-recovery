// task: PageRank with block-level parallelization (float ranks)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n: number of nodes, rows: matrix rows, cols: matrix columns, in_degrees: input degrees, out_matrix: output matrix, ranks: input/output ranks
// bounds: n > 0, rows == n, cols == n, max(in_degree) <= n
// launch: (n + blockDim.x - 1) / blockDim.x blocks, blockDim.x threads per block

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(int n, const int* rows, const int* cols, const float* in_degrees, const float* out_matrix, float* ranks) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n) return;

    float new_rank = 0.0f;
    for (int i = rows[node]; i < rows[node + 1]; ++i) {
        int neighbor = cols[i];
        new_rank += out_matrix[i] / in_degrees[neighbor];
    }

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    ranks[node] = clamp(new_rank, 0.0f, 1.0f);
}
