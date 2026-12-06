// task: BFS on a graph represented as an array of structs (int distances)
// injection_type: safe

#include <cuda_runtime.h>

struct Node {
    int id;
    int distance;
};

extern "C" __global__ void kernel_entry(Node* nodes, int numNodes, int maxDistance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numNodes) return;

    if (nodes[idx].distance > maxDistance) {
        nodes[idx].distance = -1;
    }
}
