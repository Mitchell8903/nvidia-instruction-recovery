// task: Triangle counting for undirected graph (int)
// injection_type: oob_read

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 128

// args:   A pointer to the adjacency list of the graph, A[i][j] represents an edge from i to j.
// bounds: A is a valid adjacency matrix with dimensions n x n, where n is the number of nodes in the graph.
// launch: Grid size: (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, Block size: THREADS_PER_BLOCK

extern "C" __global__ void kernel_entry(int* A, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int row_start = bid * THREADS_PER_BLOCK + tid;

    if (row_start >= n) return;

    int count = 0;
    for (int i = row_start; i <= n; i += blockDim.x) { // Out-of-bounds read here
        if (A[i] != 0) {
            for (int j = i + 1; j < n; j++) {
                if (A[j] != 0 && A[i * n + j] != 0) {
                    atomicAdd(&count, 1);
                }
            }
        }
    }

    __shared__ int shared_count[THREADS_PER_BLOCK];
    shared_count[tid] = count;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < THREADS_PER_BLOCK) {
            shared_count[tid] += shared_count[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) atomicAdd(&A[row_start * n + row_start], shared_count[0]);
}
