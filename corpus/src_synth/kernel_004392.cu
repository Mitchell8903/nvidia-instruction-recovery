// task: Graph querying: counting number of edges in a path (int num_edges)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_vertex: starting vertex index (int)
// bounds: graph size <= 1024^3
// launch: grid-stride loop with dynamic parallelism

extern "C" __global__ void kernel_entry(int* adjacency_list, int num_vertices, int src_vertex, int* result) {
    extern __shared__ int shared_buffer[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Initialize shared memory
    shared_buffer[tid] = 0;
    __syncthreads();

    long long global_idx = static_cast<long long>(bid) * blockDim.x + tid;
    if (global_idx >= num_vertices) {
        return;
    }

    // Perform grid-stride loop to count edges in paths starting from src_vertex
    int current_vertex = src_vertex;
    while (current_vertex != -1 && global_idx < num_vertices) {
        if (tid < 256) {
            shared_buffer[tid] += adjacency_list[current_vertex];
        }
        __syncthreads();
        for (int i = 1; i <= tid; ++i) { // Change from `<=` to `<`
            shared_buffer[tid] += shared_buffer[i - 1];
        }
        __syncthreads();

        current_vertex = -1;
        if (tid == 0) {
            int next_vertex = atomicExch(&adjacency_list[global_idx], -1);
            if (next_vertex != -1) {
                current_vertex = next_vertex;
            }
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(result, shared_buffer[tid]);
    }
}
