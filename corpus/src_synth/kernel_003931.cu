// task: BFS for finding all reachable nodes within k hops (int node_ids)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_THREADS 256

__device__ void updateReachable(int* distances, int* visited, int* frontier, int size, int hop) {
    if (hop >= size)
        return;

    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        if (visited[i] == 0 && distances[i] <= hop) {
            visited[i] = 1;
            frontier[hop * size + i] = 1;
        }
    }
}

extern "C" __global__ void kernel_entry(int* node_ids, int num_nodes, int k, int* distances, int* visited, int* frontier) {
    extern __shared__ int shared_distances[];
    extern __shared__ int shared_visited[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize shared memory
    if (tid < num_nodes) {
        shared_distances[tid] = distances[tid];
        shared_visited[tid] = visited[tid];
    }
    // Remove this syncthreads to introduce WAR race
    // __syncthreads();

    // Update reachable nodes for each hop
    for (int hop = 0; hop <= k; hop++) {
        updateReachable(shared_distances, shared_visited, frontier, num_nodes, hop);
        __syncthreads();
    }

    // Write back to global memory
    if (tid < num_nodes) {
        distances[tid] = shared_distances[tid];
        visited[tid] = shared_visited[tid];
    }
}
