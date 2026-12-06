// task: Graph querying: counting number of bridges (int count)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - adjacency matrix of the graph, n - number of vertices
// bounds: A is a square matrix of size n x n with 0s on the diagonal and 1s elsewhere
// launch: grid-stride loop over all pairs (i, j) where i < j

__device__ bool is_bridge(int* A, int n, int i, int j) {
    int count = 0;
    for (int k = 0; k < n; ++k) {
        if (A[i * n + k] == 1 && A[k * n + j] == 1) {
            count++;
        }
    }
    return count <= 1;
}

extern "C" __global__ void kernel_entry(int* A, int n, int* count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * (n - 1)) {
        int i = idx / n;
        int j = idx % n;
        atomicAdd(count, is_bridge(A, n, i, j)); // Removed __syncthreads()
    }
}
