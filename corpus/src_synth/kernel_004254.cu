// task: Max Clique detection: candidate expansion (int clique_nodes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   clique_nodes - number of nodes in the current clique candidate
// bounds: clique_nodes is non-negative
// launch: multiple threads can be launched with varying grid/block sizes

extern "C" __global__ void kernel_entry(int* graph, int* visited, int* max_clique, int clique_nodes) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id >= clique_nodes) return;

    bool is_safe = true;
    for (int i = 0; i < clique_nodes; ++i) {
        if (!visited[i]) continue;
        if (graph[thread_id * clique_nodes + i] == 0) {
            is_safe = false;
            break;
        }
    }

    if (is_safe) {
        visited[thread_id] = 1;
        __syncthreads();

        for (int i = 0; i < clique_nodes; ++i) {
            if (!visited[i]) continue;
            if (graph[i * clique_nodes + thread_id] == 0) {
                visited[i] = 0;
            }
        }

        __syncthreads();
        int new_clique_size = 0;
        for (int i = 0; i < clique_nodes; ++i) {
            new_clique_size += visited[i];
        }

        if (new_clique_size > *max_clique) {
            atomicMax(max_clique, new_clique_size);
        }

        // Injected barrier divergence
        if (thread_id % 2 == 0) {
            __syncthreads();
        }
    }
}
