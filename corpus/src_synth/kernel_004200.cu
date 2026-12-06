// task: Community Detection modularity calculation for int partitions
// injection_type: oob_write

#include <cuda_runtime.h>

#define PARTITION_SIZE 32

__device__ float calculateModularity(int* partition, int node, int numNodes, int* adjacencyMatrix, float* degrees) {
    int partitionSize = numNodes / blockDim.x;
    int myPartition = node / partitionSize;

    if (partition[node] != myPartition) return 0.0f;

    int count = 0;
    for (int i = 0; i < numNodes; ++i) {
        if (partition[i] == myPartition) {
            count++;
        }
    }

    float modularity = 0.0f;
    for (int i = 0; i < numNodes; ++i) {
        for (int j = 0; j < i; ++j) {
            if (partition[i] == partition[j]) {
                modularity += adjacencyMatrix[i * numNodes + j];
            }
        }
    }

    float totalEdges = degrees[node] / 2.0f;
    modularity -= totalEdges * count / ((float)numNodes * (numNodes - count));

    return modularity;
}

extern "C" __global__ void kernel_entry(int* partition, int numNodes, int* adjacencyMatrix, float* degrees, float* results) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= numNodes) return;

    results[node] = calculateModularity(partition, node, numNodes, adjacencyMatrix, degrees);
    results[node + 1] = -1.0f; // Out-of-bounds write
}
