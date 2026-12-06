// task: Build 2D triangle adjacency list from an edge list using atomic operations (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* edgeList, float* adjacencyList, int numEdges, int numVertices) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= numVertices) return;

    for (int col = 0; col < numEdges; ++col) {
        int startIdx = col * 2;
        float src = edgeList[startIdx];
        float dst = edgeList[startIdx + 1];

        if ((src == row && dst < row) || (dst == row && src < row)) {
            int targetIndex = atomicAdd(&adjacencyList[row], 1.0f);
            if (threadIdx.x % 2 == 0) {
                adjacencyList[targetIndex] = dst;
            }
        }
    }
}
