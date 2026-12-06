// task: Perform parallel graph search on a PRM using a distributed queue (int, Cooperative Groups).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* edges, int* edgeValues, int numNodes, int startNode, int* distances, int* visited) {
    extern __shared__ int sharedQueue[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    int queueHead = 0;
    int queueTail = 1;

    // Initialize shared memory
    if (tid == 0) {
        sharedQueue[0] = startNode;
    }
    __syncthreads();

    while (queueHead < queueTail && bid < numNodes) {
        const int currentNode = sharedQueue[queueHead];
        for (int i = tid; i * 2 < edgeValues[currentNode]; i += blockDim.x * 2) {
            int neighbor = edges[i + 2 * currentNode];
            if (visited[neighbor] == 0) {
                visited[neighbor] = 1;
                distances[neighbor] = distances[currentNode] + 1; // Non-atomic write
                sharedQueue[queueTail++] = neighbor;
            }
        }
        __syncthreads();
        if (tid == 0 && queueHead < queueTail) {
            queueHead++;
        }
        __syncthreads();
    }
}
