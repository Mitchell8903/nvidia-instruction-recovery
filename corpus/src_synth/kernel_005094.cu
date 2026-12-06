// task: Search `int` array for a specific element in an adjacency list (graph search, BFS-like first discovery)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   adjList: pointer to adjacency list, numVertices: number of vertices, target: target element to find, visited: array indicating visited nodes
// bounds: adjList is a valid adjacency list with numVertices elements, each element points to an int array. visited is a valid bool array.
// launch: grid-stride loop over all vertices, block size should be at least 1 and up to the number of vertices.

__device__ void findElement(int* adjList, int numVertices, int target, char* visited) {
    long long vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex >= numVertices) return;

    int* neighbors = &adjList[vertex];
    int degree = *neighbors++;
    for (int i = 0; i < degree; ++i) {
        int neighbor = neighbors[i];
        if (!visited[neighbor]) {
            visited[neighbor] = 1;
            if (neighbor == target) {
                return;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* adjList, int numVertices, int target, char* visited) {
    int tid = threadIdx.x;
    if (tid < numVertices) {
        findElement(adjList, numVertices, target, visited);
    }
}
