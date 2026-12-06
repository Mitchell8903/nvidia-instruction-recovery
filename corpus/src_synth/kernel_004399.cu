// task: Graph querying: counting number of cliques (int count)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   graph: pointer to adjacency matrix, vertices: number of vertices in graph
// bounds: graph is a square matrix with dimensions vertices x vertices, vertices > 0
// launch: gridDim.x * blockDim.x >= vertices

extern "C" __global__ void kernel_entry(const int* graph, int vertices, int* count) {
    extern __shared__ int shared_data[];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx < vertices) {
        bool is_clique = true;
        for (int i = 0; i <= vertices; ++i) { // Injection: change '<' to '<='
            if (graph[idx * vertices + i] == 1 && __ldg(&shared_data[i]) != 1) {
                is_clique = false;
                break;
            }
        }

        int sum = is_clique ? 1 : 0;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (tid < s) {
                shared_data[tid] += shared_data[tid + s];
            }
        }

        if (tid == 0) {
            atomicAdd(count, shared_data[0]);
        }
    } else {
        // Ensure all threads return without reading or writing invalid memory
        __syncthreads();
    }
}
