// task: BFS frontier generation using atomicCAS for visited flags
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ bool is_visited(int* visited_flags, int idx) {
    return atomicCAS(visited_flags + idx, 0, 1) == 0;
}

extern "C" __global__ void kernel_entry(int* frontier, int* visited_flags, int* distances, int front_size, int max_dist) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x + threadIdx.x;

    while (bid < front_size) {
        if (is_visited(visited_flags, frontier[bid])) {
            __syncthreads();
            continue;
        }

        atomicCAS(visited_flags + frontier[bid], 0, 1);

        int dist = distances[frontier[bid]];
        for (int i = 1; i <= max_dist; ++i) {
            // Out-of-bounds read here
            int next_idx = frontier[bid] + i * bid;
            if (next_idx < front_size && !is_visited(visited_flags, next_idx)) {
                distances[next_idx] = dist + 1;
            }
        }

        __syncthreads();
        bid += blockDim.x * gridDim.x;
    }
}
