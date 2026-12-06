// task: Graph coloring with `cuda::atomic_ref` for assignment (int colors)
// injection_type: safe

#include <cuda_runtime.h>

// args:   graph: pointer to adjacency matrix of graph; colors: pointer to array of vertex colors; numVertices: number of vertices in the graph;
// bounds: 0 <= vertex < numVertices, 0 <= color < maxColor
// launch: 1D block size of at least ceil(sqrt(numVertices)), grid size that covers all vertices

extern "C" __global__ void kernel_entry(int* graph, int* colors, int numVertices) {
    const int vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex >= numVertices) return;

    int currentColor = colors[vertex];
    bool validColor = true;

    for (int neighbor = 0; neighbor < numVertices; ++neighbor) {
        if (graph[vertex * numVertices + neighbor] != 0 && colors[neighbor] == currentColor) {
            validColor = false;
            break;
        }
    }

    if (!validColor) {
        int newColor = -1;
        for (newColor = 0; newColor < 256; ++newColor) { // Assuming maxColor <= 256
            bool isSafe = true;
            for (int neighbor = 0; neighbor < numVertices; ++neighbor) {
                if (graph[vertex * numVertices + neighbor] != 0 && colors[neighbor] == newColor) {
                    isSafe = false;
                    break;
                }
            }
            if (isSafe) break;
        }
        atomicExch(&colors[vertex], newColor);
    }
}
