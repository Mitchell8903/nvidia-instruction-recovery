// task: BFS active vertex update (pull-based) for int nodes
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   nodeCount: number of vertices, queueSize: size of the queue, currentNodeIdx: index of the current node in the queue, neighbors: pointer to the neighbors array, visited: pointer to the visited array, distances: pointer to the distances array
// bounds: nodeCount > 0, queueSize > 0, currentNodeIdx < nodeCount
// launch: gridDim.x = (queueSize + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(int nodeCount, int queueSize, int* currentNodeIdx, int* neighbors, char* visited, float* distances) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int globalIdx = bid * blockDim.x + tid;

    if (globalIdx >= queueSize) return;

    const int currentNode = currentNodeIdx[globalIdx];
    const float currentDistance = distances[currentNode];

    // Bounds check for neighbors array
    for (int neighborIdx = 0; neighborIdx < nodeCount; ++neighborIdx) {
        if ((long long)currentNode * nodeCount + neighborIdx >= (long long)nodeCount * nodeCount) continue;

        int neighbor = neighbors[(long long)currentNode * nodeCount + neighborIdx];
        if (neighbor == -1) break; // End of neighbors for current node

        // Bounds check for visited array
        if ((long long)neighbor < 0 || (long long)neighbor >= (long long)nodeCount) continue;

        // Bounds check for distances array
        if ((long long)neighbor < 0 || (long long)neighbor >= (long long)nodeCount) continue;

        if (!visited[neighbor]) {
            visited[neighbor] = 1;
            distances[neighbor] = currentDistance + 1.0f;
            currentNodeIdx[queueSize++] = neighbor;
        }
    }

    if (tid < 16) __syncthreads();
}
