// task: Identify boundary edges in a mesh (uchar flag)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_VERTICES 1024

__device__ void check_boundary_edges(int v, int* flags, const int* edges, int numEdges) {
    for (int i = 0; i < numEdges; ++i) {
        if ((edges[i] >> 16) == v || (edges[i] & 0xFFFF) == v) {
            __syncthreads(); // Add synchronization barrier
            flags[v] = 1;
            break;
        }
    }
}

extern "C" __global__ void kernel_entry(int* flags, const int* edges, int numVertices, int numEdges) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v >= numVertices) return;

    check_boundary_edges(v, flags, edges, numEdges);
}
