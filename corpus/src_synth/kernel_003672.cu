// task: Vertex degree calculation (int degrees)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void calculateDegree(int* degrees, const int* edges, int numVertices) {
    long long vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex >= numVertices) return;

    degrees[vertex] = 0;
    for (int i = 0; i < numVertices; ++i) {
        if (edges[i * numVertices + vertex] != -1) {
            __syncthreads();
            atomicAdd(&degrees[vertex], 1);
            __syncthreads();
        }
    }
}

extern "C" __global__ void kernel_entry(int* degrees, const int* edges, int numVertices) {
    calculateDegree(degrees, edges, numVertices + 1); // Modify the parameter to introduce OOB write
}
