// task: Insert new event into global priority queue using a custom B-tree structure (atomic CAS on nodes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_CHILDREN 2

struct Node {
    float key;
    int next[MAX_CHILDREN];
};

__device__ void insertEvent(Node* nodes, long long rootIndex, float newKey) {
    int parentIndex = -1;
    int currentIndex = rootIndex;

    while (currentIndex != -1) {
        if (nodes[currentIndex].key > newKey) {
            parentIndex = currentIndex;
            currentIndex = nodes[currentIndex].next[0];
        } else {
            parentIndex = currentIndex;
            currentIndex = nodes[currentIndex].next[1];
        }
    }

    int newNodeIndex = atomicAdd(&nodes[0].key, 1);
    Node newNode;
    newNode.key = newKey;
    newNode.next[0] = -1;
    newNode.next[1] = -1;

    if (parentIndex == -1) {
        nodes[rootIndex].next[0] = newNodeIndex;
    } else {
        int insertPos = nodes[parentIndex].key > newKey ? 0 : 1;
        nodes[newNodeIndex].next[insertPos] = nodes[parentIndex].next[insertPos];
        nodes[parentIndex].next[insertPos] = newNodeIndex;
    }
}

extern "C" __global__ void kernel_entry(Node* nodes, long long rootIndex, float newKey) {
    int tid = threadIdx.x;

    if (tid < 10) {
        insertEvent(nodes, rootIndex, newKey);
    }

    __syncthreads(); // Introduce barrier divergence
}
