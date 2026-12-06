// task: Compute vertex adjacency list for a mesh (int)
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAX_VERTICES 1024

extern "C" __global__ void kernel_entry(int* edges, int* vertices, int numVertices) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numVertices) return;

    int vertex = vertices[tid];
    int degree = 0;

    for (int i = 0; i < numVertices; ++i) {
        if (edges[i] == vertex) {
            degree++;
        }
    }

    // Assume shared memory is large enough to hold the degrees
    __shared__ int shared_degrees[MAX_VERTICES];
    shared_degrees[tid] = degree;
    __syncthreads();

    int offset = 0;
    for (int i = 1; i <= tid; ++i) {
        if (i < numVertices && vertices[i - 1] == vertex) {
            offset++;
        }
    }

    for (int i = 0; i < numVertices; ++i) {
        if (edges[i] == vertex) {
            int index = atomicAdd(&offset, 1);
            // Introducing out-of-bounds write
            edges[index + 1] = i;
        }
    }
}
