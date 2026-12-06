// task: Power transfer distribution factor (PTDF) matrix calculation (float sparse matrix)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n (number of nodes), edges (array of edge indices, 0-based), values (array of edge values), dist (array to store PTDF values)
// bounds: n > 0, edges and values have at least n-1 elements, dist has at least n*(n-1)/2 elements
// launch: n * 1 block with n threads

__device__ void power_transfer_distribution_factor(int node, int* edges, float* values, float* dist) {
    int offset = node * (node - 1);
    for (int i = 0; i < node - 1; ++i) {
        int idx = edges[i]; // Removed atomic load
        if (idx == node) continue;
        float val = values[i]; // Removed atomic load
        dist[offset + i] = val / (node - 1); // Non-atomic write
    }
}

extern "C" __global__ void kernel_entry(int n, int* edges, float* values, float* dist) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n) return;
    power_transfer_distribution_factor(node, edges, values, dist);
}
