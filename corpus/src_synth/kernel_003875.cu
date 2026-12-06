// task: Triangle counting using a specific intersection algorithm (int count)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array of vertices, B - input array of edges, C - output array of triangle counts for each vertex
// bounds: A and B are properly allocated and contain valid data, C is allocated with the same size as A
// launch: Number of blocks equals to number of vertices in A, each block processes one vertex

__device__ int intersect(int* A, int* B, int v) {
    int count = 0;
    for (int i = 0; i < 100; ++i) { // Assuming each vertex has up to 100 edges
        int u = A[B[i * 2]];
        int w = A[B[i * 2 + 1]];
        if (u != v && w != v && u != w) {
            count++;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int numVertices) {
    int v = blockIdx.x;
    if (v < numVertices) {
        atomicExch(&C[v], intersect(A, B, v));
    }
}
