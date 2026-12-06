// task: Triangle counting per vertex using int adjacency lists (sorted)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - adjacency lists, n - number of vertices
// bounds: A[i] is sorted and contains valid vertex indices for 0 <= i < n
// launch: The grid size should be at least ceil(n/256) with block size 256

extern "C" __global__ void kernel_entry(int* A, int n) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    int count = 0;
    for (int i = A[v]; i < A[v + 1]; ++i) {
        int u = A[i];
        if (u > v) {
            for (int j = A[u]; j < A[u + 1]; ++j) {
                if (A[j] >= v && A[j] < u) {
                    count++;
                }
            }
        }
    }

    // Introduce barrier divergence
    __syncthreads();
    if (v % 2 == 0) { __syncthreads(); }

    // Store the result
    A[v] = count;
}
