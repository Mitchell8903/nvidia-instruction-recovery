// task: Count connected components using sparse matrix reachability (boolean CSR)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input boolean CSR matrix, n: number of nodes
// bounds: A is a valid CSR matrix with dimensions n x n
// launch: 1D grid, 1D block, each thread processes one node

__device__ bool explore(int* rowPtr, int* colInd, bool* visited, int start) {
    if (visited[start]) return false;
    for (int i = rowPtr[start]; i < rowPtr[start + 1]; ++i) { // Removed __syncthreads() here
        int neighbor = colInd[i];
        explore(rowPtr, colInd, visited, neighbor);
    }
    visited[start] = true; // Write phase moves before read phase
    return true;
}

extern "C" __global__ void kernel_entry(int* rowPtr, int* colInd, bool* visited, int n) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node < n) {
        explore(rowPtr, colInd, visited, node);
    }
}
