// task: BFS on directed acyclic graph (DAG) (int distances)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: starting node index, n: number of nodes, adjList: adjacency list, dists: output distances
// bounds: src < n, 0 <= adjList[i][j] < n for all valid i and j, dists[0] = 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int src, int n, const int* adjList, float* dists) {
    extern __shared__ float s_dists[];

    long long globalId = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalId >= n) return;

    s_dists[threadIdx.x] = dists[globalId];
    // Removed __syncthreads() here

    for (int i = 0; i < n - 1; ++i) {
        int from = globalId;
        if (from == src && i == 0) continue;

        float minDist = s_dists[from];
        for (int j = 0; adjList[2 * from + j] != -1; ++j) {
            int to = adjList[2 * from + j];
            float newDist = s_dists[from] + 1.0f;
            if (newDist < minDist) {
                minDist = newDist;
            }
        }
        s_dists[from] = minDist; // This write could race with the read above
    }

    dists[globalId] = s_dists[threadIdx.x];
}
