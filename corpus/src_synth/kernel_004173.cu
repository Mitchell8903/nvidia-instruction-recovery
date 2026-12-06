// task: GNN node feature aggregation (float features, sum) using CSR
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   h_features: input node features (N x F)
//         csr_rowPtr: row pointers for CSR format (N+1)
//         csr_colInd: column indices for CSR format (E)
//         n_nodes: number of nodes N
//         n_edges: number of edges E
// launch: grid-stride loop, one block per node

extern "C" __global__ void kernel_entry(float* h_features, const int* csr_rowPtr, const int* csr_colInd, int n_nodes) {
    int node = blockIdx.x;
    if (node >= n_nodes) return;

    float sum = 0.0f;
    for (int edge = csr_rowPtr[node]; edge <= csr_rowPtr[node + 1]; ++edge) { // oob read
        int neighbor = csr_colInd[edge];
        sum += h_features[neighbor];
    }
    __syncthreads();

    // Write the result back to global memory
    h_features[node] = sum;
}
