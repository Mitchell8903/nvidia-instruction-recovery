// task: DFS for finding articulation points (int vertex IDs)
// injection_type: divergent_thread

// args:   adjList: pointer to adjacency list, nVertices: number of vertices, parent: parent array for DFS, visited: visited array for DFS, articulationPoints: output array for articulation points
// bounds: adjList is a valid adjacency list with size at least nVertices * 2. parent and visited are arrays of size nVertices. articulationPoints is an array of size nVertices to store the result.
// launch: (nVertices + blockDim.x - 1) / blockDim.x, 1, 1

#include <cuda_runtime.h>

__device__ void dfs(int v, const int* adjList, int nVertices, int* parent, char* visited, bool* articulationPoints) {
    static __shared__ int sharedAdjList[256];
    int numNeighbors = 0;
    int index = v * 2;
    while (index < nVertices * 2 && adjList[index] != -1) {
        sharedAdjList[numNeighbors++] = adjList[index++];
    }

    visited[v] = 1;
    __syncthreads();

    if (v == 0) {
        parent[0] = -1;
    }

    int childrenCount = 0;
    for (int i = 0; i < numNeighbors; ++i) {
        int neighbor = sharedAdjList[i];
        if (!visited[neighbor]) {
            parent[neighbor] = v;
            dfs(neighbor, adjList, nVertices, parent, visited, articulationPoints);
            childrenCount++;
            if (childrenCount > 1 || (childrenCount == 1 && parent[v] != -1)) {
                articulationPoints[v] = 1;
            }
        } else if (parent[v] != neighbor) {
            int u = v * 2 + 1;
            while (u < nVertices * 2 && adjList[u] != -1 && adjList[u] != neighbor) {
                u++;
            }
            if (u >= nVertices * 2 || adjList[u] == neighbor) {
                articulationPoints[v] = 1;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(const int* adjList, int nVertices, int* parent, char* visited, bool* articulationPoints) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nVertices) {
        dfs(v, adjList, nVertices, parent, visited, articulationPoints);
    }
}
