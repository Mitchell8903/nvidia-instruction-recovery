// task: Triangle enumeration on large graphs (long count)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* graph,
    int* triangles,
    int numNodes,
    int numEdges) {
    
    // args:   graph - pointer to adjacency list, triangles - output array for triangle counts, numNodes - number of nodes in the graph, numEdges - number of edges in the graph
    // bounds: 0 <= node < numNodes, 0 <= edge < numEdges
    // launch: grid stride loop over nodes
    
    int nodeId = blockIdx.x * blockDim.x + threadIdx.x;
    if (nodeId >= numNodes) {
        return;
    }
    
    const char* nodeStart = graph + nodeId * numEdges;
    int degree = 0;
    
    // Calculate the degree of the current node
    while (*nodeStart != -1) {
        degree++;
        nodeStart++;
    }
    
    if (degree < 2) {
        return; // A node with fewer than 2 neighbors cannot form a triangle
    }
    
    long long triangleCount = 0;
    
    // Enumerate all possible pairs of neighbors and check for triangles
    for (int i = 1; i <= degree - 1; i++) {
        int neighbor1 = graph[nodeId * numEdges + i] - 'A';
        
        for (int j = i + 1; j <= degree; j++) {
            int neighbor2 = graph[nodeId * numEdges + j] - 'A';
            
            const char* neighbor1Start = graph + neighbor1 * numEdges;
            while (*neighbor1Start != -1) {
                if (*neighbor1Start == (char)(neighbor2 + 'A')) {
                    triangleCount++;
                    break;
                }
                neighbor1Start++;
            }
        }
    }
    
    // Store the result in global memory
    triangles[nodeId] = triangleCount;
}
