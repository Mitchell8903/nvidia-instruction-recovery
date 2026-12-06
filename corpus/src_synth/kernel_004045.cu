// task: SSSP on undirected weighted graph using CSR (float weights)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_rowPtr - device pointer to row pointers of CSR matrix
//         d_colInd - device pointer to column indices of CSR matrix
//         d_weights - device pointer to edge weights of CSR matrix
//         d_dist - device pointer to distances (input/output)
//         numVertices - number of vertices in the graph
// bounds: d_rowPtr, d_colInd, d_weights, and d_dist must be valid pointers for their respective sizes
// launch: grid stride loop over vertices; assumes 1D grid layout with blockDim.x = numVertices

extern "C" __global__ void kernel_entry(long long* d_rowPtr, int* d_colInd, float* d_weights, float* d_dist, int numVertices) {
    const int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexId >= numVertices) return;

    __shared__ float sharedDist[256];
    sharedDist[threadIdx.x] = d_dist[vertexId];

    for (int i = d_rowPtr[vertexId]; i < d_rowPtr[vertexId + 1]; ++i) {
        int neighborId = d_colInd[i];
        float weight = d_weights[i];

        if (sharedDist[threadIdx.x] > sharedDist[neighborId] + weight) {
            sharedDist[threadIdx.x] = sharedDist[neighborId] + weight;
        }
    }

    // Removed __syncthreads()
    d_dist[vertexId] = sharedDist[threadIdx.x];
}
