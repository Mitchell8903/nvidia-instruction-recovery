// task: Bellman-Ford with a fixed number of iterations (float distances)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edgeCount: int, numNodes: int, edges: float**, distances: float*, sourceNode: int
// bounds: 0 <= sourceNode < numNodes, 0 < edgeCount, 0 < numNodes
// launch: blockDim.x * gridDim.x >= edgeCount, blockDim.y * gridDim.y == numNodes

__device__ void updateDistance(int node, int neighbor, float distance, float* distances) {
    if (distances[node] + distance < distances[neighbor]) {
        distances[neighbor] = distances[node] + distance;
    }
}

extern "C" __global__ void kernel_entry(int edgeCount, int numNodes, float** edges, float* distances, int sourceNode) {
    extern __shared__ char sharedData[];

    // Calculate starting index for the current block
    long long startIndex = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (startIndex >= edgeCount) return;

    // Load edges into shared memory
    float* sharedEdges = reinterpret_cast<float*>(sharedData);
    sharedEdges[threadIdx.x] = edges[startIndex][0];
    sharedEdges[blockDim.x + threadIdx.x] = edges[startIndex][1];
    __syncthreads();

    // Process edges within the block stride
    for (long long i = startIndex; i < edgeCount; i += blockDim.x * gridDim.x) {
        int node = static_cast<int>(sharedEdges[i]);
        int neighbor = static_cast<int>(sharedEdges[blockDim.x + i]);
        float distance = sharedEdges[i + 1];

        if (node == sourceNode) {
            updateDistance(node, neighbor + 1, distance, distances); // Out-of-bounds write here
        }
    }

    __syncthreads();
}
