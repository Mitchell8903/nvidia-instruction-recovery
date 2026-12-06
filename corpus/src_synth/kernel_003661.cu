// task: DFS depth calculation per vertex (int depths)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* depths, int* adjacencyList, int* degrees, int numVertices) {
    const int vertex = blockIdx.x * blockDim.x + threadIdx.x;

    if (vertex >= numVertices) {
        return;
    }

    __shared__ int stack[256];
    __shared__ int top;

    stack[0] = vertex;
    top = 1;

    while (top > 0 && top < 256) {
        const int current = stack[--top];
        if (depths[current] != -1) {
            continue;
        }
        depths[current] = depths[stack[top]] + 1; // WAW race here
        for (int i = 0; i < degrees[current]; ++i) {
            const int neighbor = adjacencyList[current * numVertices + i];
            if (neighbor >= 0 && depths[neighbor] == -1) {
                stack[top++] = neighbor;
            }
        }
    }
}
