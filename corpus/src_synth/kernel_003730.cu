// task: Bellman-Ford for SSSP using shared memory to cache node distances (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   edges: input edge list with source, destination and weight
// bounds: number of nodes is N, number of edges is E
// launch: grid size is 1, block size is N, shared memory size is 4*N*sizeof(float)
extern "C" __global__ void kernel_entry(float* distances, float** edges, int* edgeIndices, int N, int E) {
    const int node = blockIdx.x;
    extern __shared__ float sharedDistances[];

    // Initialize shared memory
    if (threadIdx.x < N) {
        sharedDistances[threadIdx.x] = (node == threadIdx.x) ? 0.0f : INFINITY;
    }
    __syncthreads();

    // Bellman-Ford iterations
    for (int iter = 1; iter <= N - 1; ++iter) {
        if (threadIdx.x < E) {
            int src = edges[iter][0];
            int dst = edges[iter][1];
            float weight = edges[iter][2];

            if (src == node && sharedDistances[src] + weight < sharedDistances[dst]) {
                sharedDistances[dst] = sharedDistances[src] + weight;
            }
        }
        __syncthreads();
    }

    // Write back to global memory
    distances[node] = sharedDistances[node];
}
