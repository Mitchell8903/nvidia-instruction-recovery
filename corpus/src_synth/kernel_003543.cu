// task: BFS bottom-up pass on CSR graph (int distances)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* distances, const int* rowPtr, const int* colIdx, int numNodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= numNodes) return;

    int start = rowPtr[node];
    int end = rowPtr[node + 1];

    for (int i = start; i < end; ++i) {
        int neighbor = colIdx[i];
        if (distances[neighbor] != -1 && distances[node] == -1) {
            distances[node] = distances[neighbor] + 1;
        }
    }

    __syncthreads();
}
