// task: Propagate agent information across a social network (float, adjacency list)
// injection_type: safe

#include <cuda_runtime.h>

// args:   agents (float*): Input array of agent information.
//         adjList (int*): Input array representing the adjacency list.
//         offsets (int*): Input array representing the offsets for the adjacency list.
//         out (float*): Output array to store propagated agent information.
// bounds: agents and adjList have at least one element, offsets has n+1 elements where n is the number of nodes.
// launch: gridDim.x * blockDim.x >= n, where n is the number of nodes.

extern "C" __global__ void kernel_entry(float* agents, int* adjList, int* offsets, float* out) {
    const long long nodeId = blockIdx.x * blockDim.x + threadIdx.x;
    if (nodeId < offsets[gridDim.x * blockDim.x]) {
        float agentInfo = agents[nodeId];
        for (int neighbor = offsets[nodeId]; neighbor < offsets[nodeId + 1]; ++neighbor) {
            int nextNodeId = adjList[neighbor];
            out[nextNodeId] = agentInfo;
        }
    }
}
