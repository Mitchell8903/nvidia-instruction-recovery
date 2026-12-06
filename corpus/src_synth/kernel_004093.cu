// task: Degree calculation for undirected graph (int degree)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   degrees: output array to store degrees, edges: input edge list, num_edges: number of edges in the list
// bounds: degrees is at least as large as the number of vertices, edges contains valid vertex indices
// launch: 1 block per vertex, each thread calculates the degree of one vertex

__device__ int atomicAddInt(int* address, int increment) {
    return atomicAdd(address, increment);
}

extern "C" __global__ void kernel_entry(int* degrees, const int* edges, long long num_edges) {
    long long vertex_id = blockIdx.x;
    if (vertex_id >= num_edges) {
        return;
    }

    int degree = 0;
    for (long long i = 0; i < num_edges; ++i) { // Removed __syncthreads() here
        if (edges[i] == vertex_id) {
            atomicAddInt(&degree, 1);
        }
    }

    degrees[vertex_id] = degree; // Write phase
}
