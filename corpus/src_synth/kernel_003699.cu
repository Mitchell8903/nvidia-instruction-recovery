// task: Graph complement generation (adjacency matrix)
// injection_type: safe

#include <cuda_runtime.h>

// args:   adj_in: input adjacency matrix, symmetrical and square, size n*n
// bounds: n > 0
// launch: grid-stride loop over rows, each thread processes one row

__device__ void complement_adj_matrix(float* adj_out, const float* adj_in, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    for (int col = 0; col < n; ++col) {
        adj_out[row * n + col] = 1.0f - adj_in[row * n + col];
    }
}

extern "C" __global__ void kernel_entry(float* adj_out, const float* adj_in, int n) {
    complement_adj_matrix(adj_out, adj_in, n);
}
