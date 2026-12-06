// task: BFS batch processing for multiple small graphs (int distances)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int getDistance(int a, int b) {
    // Example distance function
    return abs(a - b);
}

extern "C" __global__ void kernel_entry(char* distances, char* graph, int numNodes, int batchSize) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (globalIdx < batchSize * numNodes) {
        int node = globalIdx % numNodes;
        int batch = globalIdx / numNodes;
        
        for (int i = 0; i < numNodes; ++i) {
            if (threadIdx.x < 32) { // Injected barrier divergence
                __syncthreads();
            }
            distances[batch * numNodes + i] = getDistance(graph[node], graph[i]);
        }
    }
}
