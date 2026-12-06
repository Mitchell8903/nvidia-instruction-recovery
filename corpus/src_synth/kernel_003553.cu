// task: BFS with pre-fetched vertex degrees to shared memory (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: source vertex index; out: output array for parent indices; degs: input array of vertex degrees; adj: input adjacency list array; queue: output BFS queue; visited: output visited vertices array
// bounds: 0 <= src < n; 0 <= degs[i] <= max_deg; 0 <= adj[j] < n; all arrays have at least (src + queue_size) elements
// launch: gridDim.x * blockDim.x >= (src + queue_size)

extern "C" __global__ void kernel_entry(int src, int* out, const int* degs, const int* adj, int* queue, int* visited) {
    extern __shared__ int shared_degs[];

    int idx = threadIdx.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < degs[src]) {
        shared_degs[idx] = degs[adj[src * degs[src] + idx]];
    }
    __syncthreads();

    if (tid >= src) {
        out[tid] = -1; // Removed conditional
        queue[tid - src] = tid;
        visited[tid] = 0;
    }

    __syncthreads();

    for (int level = 1; level < blockDim.x + src; ++level) {
        int q_idx = __shfl_xor_sync(0xFFFFFFFF, idx, 1);
        if (q_idx < degs[src]) {
            out[queue[(tid - src + q_idx) % (blockDim.x + src)]] = queue[tid - src]; // Removed conditional
        }
        __syncthreads();

        int next_queue_idx = __shfl_xor_sync(0xFFFFFFFF, idx, 1);
        if (next_queue_idx < degs[src]) {
            int next_vertex = adj[src * degs[src] + next_queue_idx];
            if (!visited[next_vertex]) {
                visited[next_vertex] = 1;
                queue[tid - src] = next_vertex; // Removed conditional
                __syncthreads();
            }
        }
    }
}
